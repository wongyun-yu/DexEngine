"""Fast vectorized v0.7 photometric color grading & configurable lighting/room augmentation settings.

Every episode samples one deterministic `PhotometricParams` from `(clip, episode, look)` so all frames and all
cameras (`egoL`, `egoR`, `exo`) in an episode share an identical color grade (zero frame-to-frame flicker; lossless
depth stays untouched).

Performance (1280x720 uint8 RGB):
  - `apply_photometric_uint8`: fused 256-entry per-channel LUT + 3x3 Rec.601 saturation matrix (`< 1 ms/frame` on CPU
    with OpenCV SIMD, pure-NumPy fixed-point `int16` 6-LUT fallback when OpenCV is absent).
  - `apply_photometric_torch`: cached GPU/CPU tensor LUT gather + 3x3 matmul (`< 0.05 ms/frame` on CUDA).

Backwards compatibility:
  - `[PRE_APP]` safe: `numpy`, `cv2`, and `torch` are imported lazily inside functions (never at module import).
  - When `V07_AUG_ROOMS` and `V07_PHOTOMETRIC` are unset (legacy v0.6 paths/tests), both default to disabled and
    frames pass through bit-exact with zero overhead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shlex
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from dexengine.record.looks.augvis.settings import (
    ENV_AMBIENT,
    ENV_AUG_DOMAINS,
    ENV_AUG_ROOM_ID,
    ENV_AUG_ROOMS,
    ENV_BRIGHTNESS,
    ENV_CONTRAST,
    ENV_EXPOSURE,
    ENV_GAMMA,
    ENV_LIGHT_AZIMUTH,
    ENV_LIGHT_INTENSITY,
    ENV_LIGHT_TEMP,
    ENV_PHOTOMETRIC,
    ENV_SATURATION,
    ENV_WB_SHIFT,
    MARK,
    VALID_DOMAINS,
    LightingJitterCfg,
    PhotometricConfig,
    V07AugConfig,
    aug_rooms_enabled,
    describe,
    from_env,
    parse_domains,
    photometric_enabled,
)
from dexengine.record.looks.materials import blackbody_rgb

# Preserve the public configuration imports used by existing capture plugins.
__all__ = [
    "parse_domains",
    "aug_rooms_enabled",
    "photometric_enabled",
    "LightingJitterCfg",
    "PhotometricConfig",
    "V07AugConfig",
    "from_env",
    "describe",
    "MARK",
    "VALID_DOMAINS",
    "ENV_AUG_ROOMS",
    "ENV_AUG_DOMAINS",
    "ENV_AUG_ROOM_ID",
    "ENV_PHOTOMETRIC",
    "ENV_BRIGHTNESS",
    "ENV_SATURATION",
    "ENV_CONTRAST",
    "ENV_GAMMA",
    "ENV_WB_SHIFT",
    "ENV_LIGHT_TEMP",
    "ENV_EXPOSURE",
    "ENV_LIGHT_INTENSITY",
    "ENV_LIGHT_AZIMUTH",
    "ENV_AMBIENT",
    "PhotometricParams",
    "WB_REF_KELVIN",
    "LUMA_W",
    "episode_seed",
    "card_seed",
    "wb_rgb_gains",
    "sample_photometric",
    "apply_photometric_uint8",
    "apply_photometric_torch",
    "apply_photometric_cap",
    "main",
]

WB_REF_KELVIN = 5200.0
LUMA_W: tuple[float, float, float] = (0.299, 0.587, 0.114)

_LUT_CACHE: dict[tuple[float, float, float, float, float], dict[str, Any]] = {}
_LUT_LOCK = threading.Lock()
_TORCH_CACHE: dict[tuple[tuple[float, float, float, float, float], str], tuple[Any, Any]] = {}
_SCRATCH = threading.local()


@dataclass(frozen=True)
class PhotometricParams:
    """Deterministic per-episode photometric grading parameters (shared across every frame & camera)."""

    brightness: float = 1.0
    saturation: float = 1.0
    contrast: float = 1.0
    gamma: float = 1.0
    wb_kelvin_shift: float = 0.0
    seed: int | None = None

    @classmethod
    def identity(cls) -> PhotometricParams:
        return cls()

    def is_identity(self) -> bool:
        return (
            abs(self.brightness - 1.0) < 1e-6
            and abs(self.saturation - 1.0) < 1e-6
            and abs(self.contrast - 1.0) < 1e-6
            and abs(self.gamma - 1.0) < 1e-6
            and abs(self.wb_kelvin_shift) < 1e-3
        )

    def cache_key(self) -> tuple[float, float, float, float, float]:
        return (
            round(float(self.brightness), 6),
            round(float(self.saturation), 6),
            round(float(self.contrast), 6),
            round(float(self.gamma), 6),
            round(float(self.wb_kelvin_shift), 3),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "brightness": round(float(self.brightness), 4),
            "saturation": round(float(self.saturation), 4),
            "contrast": round(float(self.contrast), 4),
            "gamma": round(float(self.gamma), 4),
            "wb_kelvin_shift": round(float(self.wb_kelvin_shift), 1),
            "identity": self.is_identity(),
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PhotometricParams:
        return cls(
            brightness=float(data.get("brightness", 1.0)),
            saturation=float(data.get("saturation", 1.0)),
            contrast=float(data.get("contrast", 1.0)),
            gamma=float(data.get("gamma", 1.0)),
            wb_kelvin_shift=float(data.get("wb_kelvin_shift", 0.0)),
            seed=int(data["seed"]) if data.get("seed") is not None else None,
        )

    def describe(self) -> str:
        if self.is_identity():
            return "identity"
        return (
            f"B={self.brightness:.3f} S={self.saturation:.3f} C={self.contrast:.3f} "
            f"G={self.gamma:.3f} WB={self.wb_kelvin_shift:+.0f}K"
        )


def episode_seed(clip: str, episode: str | int, look: str) -> int:
    """Deterministic 48-bit seed derived from `(clip, episode, look)` (identical across platforms)."""
    digest = hashlib.sha256(f"v07_photo|{clip}|{episode}|{look}".encode()).hexdigest()[:12]
    return int(digest, 16)


def card_seed(clip: str, spec: dict) -> int:
    """Keep the first visual draw identical. A brightness retry changes the card, never its placement."""
    name = str(spec.get("name") or "")
    spare = spec.get("spare")
    if spare is not None:
        # The spare retains the original name and place_seed for depth sharing. Its key and
        # index identify the visual draw, including a full replay of an early-aborted winner.
        name = f"{name}|{spare['key']}|spare:{spare['k']}"
    return episode_seed(clip, str(spec.get("place_seed", 0)), name)


def wb_rgb_gains(wb_kelvin_shift: float, *, ref_kelvin: float = WB_REF_KELVIN) -> tuple[float, float, float]:
    """Luma-preserving RGB channel balance multipliers for a camera WB shift in Kelvin.

    Matches RTX Iray tonemapper whitepoint convention: positive `wb_kelvin_shift` raises camera whitepoint Kelvin
    (warmer image -> higher R/B ratio), negative lowers whitepoint Kelvin (cooler image -> higher B/R ratio).
    """
    shift = float(wb_kelvin_shift)
    if abs(shift) < 1e-3:
        return (1.0, 1.0, 1.0)
    k_ref = max(2000.0, min(10000.0, float(ref_kelvin)))
    k_dst = max(2000.0, min(10000.0, k_ref + shift))
    ref_rgb = blackbody_rgb(k_ref)
    dst_rgb = blackbody_rgb(k_dst)
    raw = [ref_rgb[i] / max(dst_rgb[i], 1e-4) for i in range(3)]
    luma = LUMA_W[0] * raw[0] + LUMA_W[1] * raw[1] + LUMA_W[2] * raw[2]
    scale = 1.0 / max(luma, 1e-4)
    return (raw[0] * scale, raw[1] * scale, raw[2] * scale)


def sample_photometric(seed: int, cfg: PhotometricConfig | None = None) -> PhotometricParams:
    """Deterministically sample per-episode photometric parameters from `seed` and `cfg`."""
    c = PhotometricConfig() if cfg is None else cfg
    if not c.enabled:
        return PhotometricParams.identity()
    h = int(hashlib.sha256(f"v07_sample_photo|{int(seed)}".encode()).hexdigest()[:16], 16)
    rng = random.Random(h)
    return PhotometricParams(
        brightness=round(rng.uniform(*c.brightness), 4),
        saturation=round(rng.uniform(*c.saturation), 4),
        contrast=round(rng.uniform(*c.contrast), 4),
        gamma=round(rng.uniform(*c.gamma), 4),
        wb_kelvin_shift=round(rng.uniform(*c.wb_kelvin_shift), 1),
        seed=int(seed),
    )


def _build_luts(params: PhotometricParams) -> dict[str, Any]:
    """Build and cache per-channel float/uint8/int16 LUTs and 3x3 saturation matrix for `params`."""
    key = params.cache_key()
    with _LUT_LOCK:
        hit = _LUT_CACHE.get(key)
        if hit is not None:
            return hit

    import numpy as np

    u = np.arange(256, dtype=np.float32) * (1.0 / 255.0)
    wb = wb_rgb_gains(params.wb_kelvin_shift)
    b, c, g, s = float(params.brightness), float(params.contrast), float(params.gamma), float(params.saturation)
    f_ch = []
    for k in range(3):
        v = np.clip(u * (wb[k] * b), 0.0, 1.0)
        v = np.clip((v - 0.5) * c + 0.5, 0.0, 1.0)
        if abs(g - 1.0) > 1e-6:
            v = np.power(v, g)
        f_ch.append(v * 255.0)
    lut_f32 = np.stack(f_ch, axis=0).astype(np.float32)  # (3, 256)
    lut_u8 = np.clip(np.rint(lut_f32), 0.0, 255.0).astype(np.uint8)  # (3, 256)
    lut_cv = np.ascontiguousarray(lut_u8.T).reshape(256, 1, 3)

    wr, wg, wb_w = LUMA_W
    om = 1.0 - s
    sat_m = np.array(
        [
            [s + om * wr, om * wg, om * wb_w],
            [om * wr, s + om * wg, om * wb_w],
            [om * wr, om * wg, s + om * wb_w],
        ],
        dtype=np.float32,
    )
    q = 32.0
    entry = {
        "lut_f32": lut_f32,
        "lut_u8": lut_u8,
        "lut_cv": lut_cv,
        "sat_m": sat_m,
        "sat_identity": abs(s - 1.0) < 1e-6,
        "qr": np.rint(om * wr * f_ch[0] * q + 16.0).astype(np.int16),
        "qg": np.rint(om * wg * f_ch[1] * q).astype(np.int16),
        "qb": np.rint(om * wb_w * f_ch[2] * q).astype(np.int16),
        "sr": np.rint(s * f_ch[0] * q).astype(np.int16),
        "sg": np.rint(s * f_ch[1] * q).astype(np.int16),
        "sb": np.rint(s * f_ch[2] * q).astype(np.int16),
    }
    with _LUT_LOCK:
        if len(_LUT_CACHE) >= 64:
            _LUT_CACHE.clear()
        _LUT_CACHE[key] = entry
    return entry


def _thread_scratch(shape: tuple[int, ...]):
    import numpy as np

    buf = getattr(_SCRATCH, "buf", None)
    # Ego and exo alternate resolutions. Retain only the largest scratch allocation per thread.
    size = int(np.prod(shape))
    if buf is None or buf.size < size:
        buf = np.empty(size, dtype=np.uint8)
        _SCRATCH.buf = buf
    return buf[:size].reshape(shape)


def _apply_numpy_i16(arr, tab: dict[str, Any], out) -> Any:
    """Pure-NumPy fixed-point `int16` 6-LUT fallback (exact within <= 1 LSB, zero OpenCV dependency)."""
    import numpy as np

    if tab["sat_identity"]:
        lu = tab["lut_u8"]
        np.take(lu[0], arr[..., 0], out=out[..., 0])
        np.take(lu[1], arr[..., 1], out=out[..., 1])
        np.take(lu[2], arr[..., 2], out=out[..., 2])
        return out
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    base = np.take(tab["qr"], r)
    base += np.take(tab["qg"], g)
    base += np.take(tab["qb"], b)
    tmp = np.empty_like(base)
    for ch, sl, src in ((0, tab["sr"], r), (1, tab["sg"], g), (2, tab["sb"], b)):
        np.take(sl, src, out=tmp)
        tmp += base
        np.right_shift(tmp, 5, out=tmp)
        np.clip(tmp, 0, 255, out=tmp)
        out[..., ch] = tmp
    return out


def apply_photometric_uint8(rgb, params: PhotometricParams, *, out=None, use_cv2: bool = True):
    """Apply photometric grade to `(H, W, 3)` or `(T, H, W, 3)` uint8 RGB image(s).

    Identity params return a bit-exact copy. Output is always contiguous `uint8` in `[0, 255]`.
    """
    import numpy as np

    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        raise TypeError(f"{MARK} expected uint8 RGB array, got dtype={arr.dtype}")
    if arr.ndim not in (3, 4) or arr.shape[-1] != 3:
        raise ValueError(f"{MARK} expected shape (H, W, 3) or (T, H, W, 3), got {arr.shape}")
    if params.is_identity():
        if out is not None:
            np.copyto(out, arr)
            return out
        return np.ascontiguousarray(arr).copy()

    tab = _build_luts(params)
    dst = np.empty(arr.shape, dtype=np.uint8) if out is None else out
    if use_cv2:
        try:
            import cv2
        except ImportError:
            cv2 = None
        if cv2 is not None:
            flat_in = np.ascontiguousarray(arr).reshape(-1, arr.shape[-2], 3)
            flat_out = dst.reshape(flat_in.shape)
            if tab["sat_identity"]:
                cv2.LUT(flat_in, tab["lut_cv"], dst=flat_out)
                return dst
            mid = _thread_scratch(flat_in.shape)
            cv2.LUT(flat_in, tab["lut_cv"], dst=mid)
            cv2.transform(mid, tab["sat_m"], dst=flat_out)
            return dst
    return _apply_numpy_i16(arr, tab, dst)


def apply_photometric_torch(rgb, params: PhotometricParams):
    """GPU/CPU Torch tensor fast path (`< 0.05 ms/frame` on CUDA) for `(H, W, 3)` or `(T, H, W, 3)` tensors."""
    import torch

    if rgb.ndim not in (3, 4) or rgb.shape[-1] != 3:
        raise ValueError(f"{MARK} expected shape (H, W, 3) or (T, H, W, 3), got {tuple(rgb.shape)}")
    if params.is_identity():
        return rgb.clone()

    tab = _build_luts(params)
    dev_key = (params.cache_key(), str(rgb.device))
    cached = _TORCH_CACHE.get(dev_key)
    if cached is None:
        lut_t = torch.from_numpy(tab["lut_f32"]).to(device=rgb.device, dtype=torch.float32)
        sat_t = torch.from_numpy(tab["sat_m"].T.copy()).to(device=rgb.device, dtype=torch.float32)
        if len(_TORCH_CACHE) >= 64:
            _TORCH_CACHE.clear()
        _TORCH_CACHE[dev_key] = (lut_t, sat_t)
    else:
        lut_t, sat_t = cached

    is_u8 = rgb.dtype == torch.uint8
    idx = rgb.long() if is_u8 else rgb.clamp(0.0, 1.0).mul(255.0).round().long()
    out = torch.stack((lut_t[0][idx[..., 0]], lut_t[1][idx[..., 1]], lut_t[2][idx[..., 2]]), dim=-1)
    if not tab["sat_identity"]:
        out = torch.matmul(out, sat_t)
    if is_u8:
        return out.clamp_(0.0, 255.0).round_().to(torch.uint8)
    return out.mul_(1.0 / 255.0).clamp_(0.0, 1.0).to(rgb.dtype)


def apply_photometric_cap(
    cap: dict[str, Any],
    params: PhotometricParams | None,
    *,
    cam_keys: tuple[str, ...] = ("egoL", "egoR", "exo"),
) -> dict[str, Any]:
    """Apply `params` to RGB camera entries of a capture dict; depth (`depth_m`) stays untouched."""
    if params is None or params.is_identity():
        return cap
    graded = dict(cap)
    for key in cam_keys:
        if key in cap and cap[key] is not None:
            graded[key] = apply_photometric_uint8(cap[key], params)
    return graded


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Inspect, sample, or benchmark v0.7 photometric & lighting augmentation.")
    ap.add_argument("--show-env", action="store_true", help="Print resolved V07_* env configuration")
    ap.add_argument("--sample", type=int, default=None, help="Sample deterministic PhotometricParams for SEED")
    ap.add_argument("--benchmark", action="store_true", help="Benchmark 1280x720 uint8 CPU grading latency")
    ap.add_argument("--export-env", action="store_true", help="Print shell export commands for resolved settings")
    ap.add_argument("--brightness", help="Brightness jitter (e.g. 0.15 or 0.85,1.15)")
    ap.add_argument("--saturation", help="Saturation jitter (e.g. 0.20 or 0.80,1.20)")
    ap.add_argument("--contrast", help="Contrast jitter (e.g. 0.15 or 0.85,1.15)")
    ap.add_argument("--gamma", help="Gamma jitter (e.g. 0.08 or 0.92,1.08)")
    ap.add_argument("--wb-shift", help="White-balance shift in K (e.g. 600 or -600,600)")
    ap.add_argument("--temp-range", help="Light color temperature range in K (e.g. 3500,6200)")
    ap.add_argument("--exposure-jitter", help="Exposure jitter (e.g. 0.15 or 0.85,1.15)")
    ap.add_argument("--intensity-jitter", help="Light intensity jitter (e.g. 0.18 or 0.82,1.18)")
    ap.add_argument("--azimuth-jitter", help="Key-light azimuth jitter in deg (e.g. 45 or -45,45)")
    ap.add_argument("--domains", help="Comma-separated domain filter or 'all'")
    ap.add_argument("--room-id", help="Pin a specific room ID")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    return ap


def _env_overrides_from_args(args: argparse.Namespace) -> dict[str, str]:
    env = dict(os.environ)
    mapping = (
        (ENV_BRIGHTNESS, args.brightness),
        (ENV_SATURATION, args.saturation),
        (ENV_CONTRAST, args.contrast),
        (ENV_GAMMA, args.gamma),
        (ENV_WB_SHIFT, args.wb_shift),
        (ENV_LIGHT_TEMP, args.temp_range),
        (ENV_EXPOSURE, args.exposure_jitter),
        (ENV_LIGHT_INTENSITY, args.intensity_jitter),
        (ENV_LIGHT_AZIMUTH, args.azimuth_jitter),
        (ENV_AUG_DOMAINS, args.domains),
        (ENV_AUG_ROOM_ID, args.room_id),
    )
    for key, val in mapping:
        if val is not None:
            env[key] = str(val)
    return env


def _run_benchmark() -> dict[str, float]:
    import numpy as np

    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
    params = PhotometricParams(brightness=1.08, saturation=1.15, contrast=1.05, gamma=0.96, wb_kelvin_shift=320.0)
    out = np.empty_like(img)
    apply_photometric_uint8(img, params, out=out)
    n_iter = 50
    t0 = time.perf_counter()
    for _ in range(n_iter):
        apply_photometric_uint8(img, params, out=out)
    cv_ms = (time.perf_counter() - t0) / n_iter * 1000.0
    t1 = time.perf_counter()
    for _ in range(10):
        apply_photometric_uint8(img, params, out=out, use_cv2=False)
    np_ms = (time.perf_counter() - t1) / 10 * 1000.0
    return {"height": 720, "width": 1280, "fast_ms": round(cv_ms, 3), "numpy_fallback_ms": round(np_ms, 3)}


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    env = _env_overrides_from_args(args)
    cfg = from_env(env)
    payload: dict[str, Any] = {"config": cfg.to_dict(), "summary": cfg.describe()}
    if args.sample is not None:
        pcfg = replace(cfg.photometric, enabled=True)
        payload["sample"] = sample_photometric(args.sample, pcfg).to_dict()
    if args.benchmark:
        payload["benchmark"] = _run_benchmark()
    if args.export_env:
        for k, v in cfg.to_env().items():
            print(f"export {k}={shlex.quote(v)}")
        return
    if args.json or args.benchmark or args.sample is not None:
        print(json.dumps(payload, indent=2))
    else:
        print(cfg.describe())


if __name__ == "__main__":
    main()
