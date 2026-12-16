"""Room, lighting and colour settings shared by augmentation planning and rendering."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

MARK = "[V07_PHOTO]"
VALID_DOMAINS: tuple[str, ...] = ("factory", "robotics_lab", "outdoor", "home", "commercial", "workshop")
ENV_AUG_ROOMS = "V07_AUG_ROOMS"
ENV_AUG_DOMAINS = "V07_AUG_DOMAINS"
ENV_AUG_ROOM_ID = "V07_AUG_ROOM_ID"
ENV_PHOTOMETRIC = "V07_PHOTOMETRIC"
ENV_BRIGHTNESS = "V07_BRIGHTNESS_JITTER"
ENV_SATURATION = "V07_SATURATION_JITTER"
ENV_CONTRAST = "V07_CONTRAST_JITTER"
ENV_GAMMA = "V07_GAMMA_JITTER"
ENV_WB_SHIFT = "V07_WB_SHIFT_K"
ENV_LIGHT_TEMP = "V07_LIGHT_TEMP_RANGE"
ENV_EXPOSURE = "V07_EXPOSURE_JITTER"
ENV_LIGHT_INTENSITY = "V07_LIGHT_INTENSITY_JITTER"
ENV_LIGHT_AZIMUTH = "V07_LIGHT_AZIMUTH_JITTER_DEG"
ENV_AMBIENT = "V07_AMBIENT_JITTER"

_TRUTHY = ("1", "true", "yes", "on")
_FALSY = ("0", "false", "no", "off")


def _parse_bool(raw: str | None, *, default: bool = False) -> bool:
    if raw is None or not str(raw).strip():
        return default
    val = str(raw).strip().lower()
    if val in _TRUTHY:
        return True
    if val in _FALSY:
        return False
    raise ValueError(f"{MARK} invalid boolean env value {raw!r}")


def _parse_scale_range(raw: str | None, default: tuple[float, float], *, min_val: float = 0.0) -> tuple[float, float]:
    """Parse either symmetric jitter (`'0.15'` -> `(0.85, 1.15)`) or explicit `'lo,hi'` pair."""
    if raw is None or not str(raw).strip():
        return default
    text = str(raw).strip()
    if "," in text:
        parts = [p.strip() for p in text.split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"{MARK} expected 'lo,hi' or scalar jitter, got {raw!r}")
        lo, hi = float(parts[0]), float(parts[1])
    else:
        jit = abs(float(text))
        lo, hi = 1.0 - jit, 1.0 + jit
    lo = max(min_val, lo)
    hi = max(lo, hi)
    return (round(lo, 6), round(hi, 6))


def _parse_sym_range(raw: str | None, default: tuple[float, float]) -> tuple[float, float]:
    """Parse symmetric signed jitter (`'600'` -> `(-600.0, 600.0)`) or explicit `'lo,hi'` pair."""
    if raw is None or not str(raw).strip():
        return default
    text = str(raw).strip()
    if "," in text:
        parts = [p.strip() for p in text.split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"{MARK} expected 'lo,hi' or scalar magnitude, got {raw!r}")
        lo, hi = float(parts[0]), float(parts[1])
    else:
        mag = abs(float(text))
        lo, hi = -mag, mag
    if lo > hi:
        lo, hi = hi, lo
    return (round(lo, 6), round(hi, 6))


def _parse_pair(raw: str | None, default: tuple[float, float]) -> tuple[float, float]:
    """Parse explicit `'lo,hi'` (or single pinned value `'5000'` -> `(5000, 5000)`)."""
    if raw is None or not str(raw).strip():
        return default
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if len(parts) == 1:
        v = float(parts[0])
        return (v, v)
    if len(parts) != 2:
        raise ValueError(f"{MARK} expected 'lo,hi' range, got {raw!r}")
    lo, hi = float(parts[0]), float(parts[1])
    return (min(lo, hi), max(lo, hi))


def parse_domains(raw: str | None) -> tuple[str, ...] | None:
    """Parse `V07_AUG_DOMAINS` (`'all'`/empty -> `None`, else validated tuple of domain IDs)."""
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if not text or text in ("all", "*"):
        return None
    doms = tuple(dict.fromkeys(p.strip().lower() for p in text.split(",") if p.strip()))
    bad = [d for d in doms if d not in VALID_DOMAINS]
    if bad:
        raise ValueError(f"{MARK} unknown domains {bad}; valid: {VALID_DOMAINS}")
    return doms or None


def aug_rooms_enabled(env: Mapping[str, str] | None = None) -> bool:
    """True when `V07_AUG_ROOMS=1` (opt-in env; defaults to False when unset to keep legacy v0.6 bit-exact)."""
    src = os.environ if env is None else env
    return _parse_bool(src.get(ENV_AUG_ROOMS), default=False)


def photometric_enabled(env: Mapping[str, str] | None = None) -> bool:
    """True when `V07_PHOTOMETRIC=1`, or when unset and `V07_AUG_ROOMS=1`."""
    src = os.environ if env is None else env
    raw = src.get(ENV_PHOTOMETRIC)
    if raw is not None and str(raw).strip():
        return _parse_bool(raw, default=False)
    return aug_rooms_enabled(src)


@dataclass(frozen=True)
class LightingJitterCfg:
    """Configurable per-episode stage lighting & exposure jitter ranges for v0.7 rooms."""

    kelvin_range: tuple[float, float] = (3500.0, 6200.0)
    exposure_scale: tuple[float, float] = (0.85, 1.15)
    intensity_scale: tuple[float, float] = (0.82, 1.18)
    azimuth_deg: tuple[float, float] = (-45.0, 45.0)
    ambient_scale: tuple[float, float] = (0.80, 1.20)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> LightingJitterCfg:
        src = os.environ if env is None else env
        return cls(
            kelvin_range=_parse_pair(src.get(ENV_LIGHT_TEMP), cls.kelvin_range),
            exposure_scale=_parse_scale_range(src.get(ENV_EXPOSURE), cls.exposure_scale, min_val=0.25),
            intensity_scale=_parse_scale_range(src.get(ENV_LIGHT_INTENSITY), cls.intensity_scale, min_val=0.20),
            azimuth_deg=_parse_sym_range(src.get(ENV_LIGHT_AZIMUTH), cls.azimuth_deg),
            ambient_scale=_parse_scale_range(src.get(ENV_AMBIENT), cls.ambient_scale, min_val=0.10),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kelvin_range": list(self.kelvin_range),
            "exposure_scale": list(self.exposure_scale),
            "intensity_scale": list(self.intensity_scale),
            "azimuth_deg": list(self.azimuth_deg),
            "ambient_scale": list(self.ambient_scale),
        }

    def describe(self) -> str:
        k0, k1 = self.kelvin_range
        e0, e1 = self.exposure_scale
        i0, i1 = self.intensity_scale
        a0, a1 = self.azimuth_deg
        return f"temp={k0:.0f}-{k1:.0f}K exp=[{e0:.2f},{e1:.2f}] int=[{i0:.2f},{i1:.2f}] az=[{a0:+.0f},{a1:+.0f}]deg"


@dataclass(frozen=True)
class PhotometricConfig:
    """Configurable post-render photometric augmentation ranges (overridable via `V07_*` env vars)."""

    enabled: bool = True
    brightness: tuple[float, float] = (0.85, 1.15)
    saturation: tuple[float, float] = (0.80, 1.20)
    contrast: tuple[float, float] = (0.85, 1.15)
    gamma: tuple[float, float] = (0.92, 1.08)
    wb_kelvin_shift: tuple[float, float] = (-600.0, 600.0)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> PhotometricConfig:
        src = os.environ if env is None else env
        return cls(
            enabled=photometric_enabled(src),
            brightness=_parse_scale_range(src.get(ENV_BRIGHTNESS), cls.brightness, min_val=0.10),
            saturation=_parse_scale_range(src.get(ENV_SATURATION), cls.saturation, min_val=0.0),
            contrast=_parse_scale_range(src.get(ENV_CONTRAST), cls.contrast, min_val=0.10),
            gamma=_parse_scale_range(src.get(ENV_GAMMA), cls.gamma, min_val=0.25),
            wb_kelvin_shift=_parse_sym_range(src.get(ENV_WB_SHIFT), cls.wb_kelvin_shift),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "brightness": list(self.brightness),
            "saturation": list(self.saturation),
            "contrast": list(self.contrast),
            "gamma": list(self.gamma),
            "wb_kelvin_shift": list(self.wb_kelvin_shift),
        }

    def describe(self) -> str:
        if not self.enabled:
            return "photometric=off"
        b0, b1 = self.brightness
        s0, s1 = self.saturation
        c0, c1 = self.contrast
        g0, g1 = self.gamma
        w0, w1 = self.wb_kelvin_shift
        return (
            f"photometric=on B=[{b0:.2f},{b1:.2f}] S=[{s0:.2f},{s1:.2f}] "
            f"C=[{c0:.2f},{c1:.2f}] G=[{g0:.2f},{g1:.2f}] WB=[{w0:+.0f},{w1:+.0f}]K"
        )


@dataclass(frozen=True)
class V07AugConfig:
    """Unified v0.7 visual augmentation config (40-scene rooms + lighting jitter + photometric grading)."""

    aug_rooms: bool = False
    domains: tuple[str, ...] | None = None
    room_id: str | None = None
    lighting: LightingJitterCfg = field(default_factory=LightingJitterCfg)
    photometric: PhotometricConfig = field(default_factory=lambda: PhotometricConfig(enabled=False))

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> V07AugConfig:
        src = os.environ if env is None else env
        rid = str(src.get(ENV_AUG_ROOM_ID, "") or "").strip() or None
        return cls(
            aug_rooms=aug_rooms_enabled(src),
            domains=parse_domains(src.get(ENV_AUG_DOMAINS)),
            room_id=rid,
            lighting=LightingJitterCfg.from_env(src),
            photometric=PhotometricConfig.from_env(src),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "aug_rooms": self.aug_rooms,
            "domains": list(self.domains) if self.domains else "all",
            "room_id": self.room_id,
            "lighting": self.lighting.to_dict(),
            "photometric": self.photometric.to_dict(),
        }

    def to_env(self) -> dict[str, str]:
        """Serialize all resolved settings so a worker can reproduce this configuration."""
        values = {
            ENV_AUG_ROOMS: "1" if self.aug_rooms else "0",
            ENV_AUG_DOMAINS: ",".join(self.domains) if self.domains else "all",
            ENV_AUG_ROOM_ID: self.room_id or "",
            ENV_PHOTOMETRIC: "1" if self.photometric.enabled else "0",
        }
        ranges = {
            ENV_BRIGHTNESS: self.photometric.brightness,
            ENV_SATURATION: self.photometric.saturation,
            ENV_CONTRAST: self.photometric.contrast,
            ENV_GAMMA: self.photometric.gamma,
            ENV_WB_SHIFT: self.photometric.wb_kelvin_shift,
            ENV_LIGHT_TEMP: self.lighting.kelvin_range,
            ENV_EXPOSURE: self.lighting.exposure_scale,
            ENV_LIGHT_INTENSITY: self.lighting.intensity_scale,
            ENV_LIGHT_AZIMUTH: self.lighting.azimuth_deg,
            ENV_AMBIENT: self.lighting.ambient_scale,
        }
        return {**values, **{k: f"{lo},{hi}" for k, (lo, hi) in ranges.items()}}

    def describe(self) -> str:
        doms = ",".join(self.domains) if self.domains else "all"
        pin = f" pin={self.room_id}" if self.room_id else ""
        return (
            f"rooms={'on' if self.aug_rooms else 'off'}({doms}{pin}) | "
            f"{self.lighting.describe()} | {self.photometric.describe()}"
        )


def from_env(env: Mapping[str, str] | None = None) -> V07AugConfig:
    """Parse all `V07_*` visual augmentation environment variables into a `V07AugConfig`."""
    return V07AugConfig.from_env(env)


def describe(cfg: V07AugConfig | PhotometricConfig | LightingJitterCfg | None = None) -> str:
    """Format a compact one-line summary for logs and episode metadata."""
    target = from_env() if cfg is None else cfg
    return target.describe()
