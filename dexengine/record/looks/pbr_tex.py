"""Deterministic tileable 3-channel procedural PBR textures (albedo, roughness, normal) for UV-less triplanar OmniPBR.

Generates seamlessly periodic 256x256 PNG maps using pure NumPy + PIL so every robot link, dexterous hand, and
untextured object receives realistic surface micro-structure without external texture downloads:
  - `brushed`   : directional anisotropic CNC brushed aluminum / stainless steel / titanium
  - `beadblast` : isotropic fine bead-blasted anodized aluminum / satin industrial polymer shell
  - `silicone`  : soft-touch velvety matte tactile micro-stipple elastomer (fingertips, grips)
  - `fabric`    : woven cross-knit / twill technical cloth (Wuji2 glove, textiles)
  - `wood`      : multi-frequency organic wood-grain rings and longitudinal fiber striations
  - `ceramic`   : stoneware glaze mottling with subtle micro-speckle and soft orange-peel normal
  - `organic`   : mottled natural fruit/organic skin pores with soft cellular hue variation
  - `leather`   : fine pebbled matte elastomer / camera leatherette grain
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np

PATTERNS = ("brushed", "beadblast", "silicone", "fabric", "wood", "ceramic", "organic", "leather")
DEFAULT_SIZE = 256


def _lin_to_srgb(arr: np.ndarray) -> np.ndarray:
    a = np.clip(arr, 0.0, 1.0)
    return np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(np.maximum(a, 1e-8), 1.0 / 2.4) - 0.055)


def _periodic_blur(field: np.ndarray, sigma_x: float, sigma_y: float) -> np.ndarray:
    """Exact seamlessly periodic 2D Gaussian filter in FFT space."""
    h, w = field.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    filt = np.exp(-2.0 * (np.pi**2) * ((fx * sigma_x) ** 2 + (fy * sigma_y) ** 2))
    out = np.fft.irfft2(np.fft.rfft2(field) * filt, s=(h, w))
    std = float(out.std())
    return out / max(std, 1e-6)


def _fbm(rng: np.random.Generator, n: int, octaves: tuple[tuple[float, float, float], ...]) -> np.ndarray:
    """Normalized periodic multi-octave fractional noise: each octave is `(sigma_x, sigma_y, weight)`."""
    acc = np.zeros((n, n), dtype=np.float64)
    w_sum = 0.0
    for sx, sy, wt in octaves:
        acc += wt * _periodic_blur(rng.standard_normal((n, n)), sx, sy)
        w_sum += abs(wt)
    acc /= max(w_sum, 1e-6)
    return acc / max(float(acc.std()), 1e-6)


def _height_to_normal(height: np.ndarray, strength: float) -> np.ndarray:
    """Periodic Sobel-like central-difference heightfield -> tangent-space RGB normal map in [0, 255]."""
    gx = 0.5 * (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    gy = 0.5 * (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    nx, ny, nz = -gx, -gy, np.ones_like(height)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    rgb = np.stack((nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5), axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def _pattern_fields(
    pattern: str, rng: np.random.Generator, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Return `(albedo_delta, rough_delta, height, alb_amp, rgh_amp, norm_strength)` normalized ~N(0, 1)."""
    y, x = np.mgrid[0:n, 0:n] / float(n)
    if pattern == "brushed":
        streaks = _fbm(rng, n, ((18.0, 0.7, 0.65), (9.0, 0.4, 0.35)))
        micro = _fbm(rng, n, ((1.0, 1.0, 1.0),))
        h = 0.85 * streaks + 0.15 * micro
        return 0.7 * streaks + 0.3 * micro, -0.5 * streaks + 0.5 * micro, h, 0.04, 0.055, 0.35
    if pattern == "silicone":
        stipple = _fbm(rng, n, ((0.7, 0.7, 0.60), (1.6, 1.6, 0.40)))
        macro = _fbm(rng, n, ((8.0, 8.0, 1.0),))
        return 0.4 * stipple + 0.6 * macro, 0.7 * stipple + 0.3 * macro, stipple, 0.035, 0.06, 0.90
    if pattern == "fabric":
        # Fine twill / technical knit weave (32 threads across tile) + organic yarn variation
        k = 32.0 * 2.0 * np.pi
        warp = np.sin(k * x) * np.cos(0.5 * k * y + 0.5 * k * x)
        weft = np.sin(k * y) * np.cos(0.5 * k * x - 0.5 * k * y)
        weave = 0.55 * warp + 0.45 * weft
        weave /= max(float(weave.std()), 1e-6)
        yarn = _fbm(rng, n, ((2.2, 2.2, 0.5), (10.0, 10.0, 0.5)))
        h = 0.80 * weave + 0.20 * yarn
        return 0.70 * weave + 0.30 * yarn, -0.50 * weave + 0.50 * yarn, h, 0.14, 0.08, 1.45
    if pattern == "wood":
        warp = _fbm(rng, n, ((16.0, 4.0, 0.7), (6.0, 2.0, 0.3)))
        rings = np.sin(2.0 * np.pi * (4.0 * y + 0.32 * warp))
        rings /= max(float(rings.std()), 1e-6)
        fibers = _fbm(rng, n, ((22.0, 0.8, 0.75), (8.0, 0.5, 0.25)))
        h = 0.45 * rings + 0.55 * fibers
        return 0.65 * rings + 0.35 * fibers, -0.4 * rings + 0.6 * fibers, h, 0.14, 0.10, 0.95
    if pattern == "ceramic":
        glaze = _fbm(rng, n, ((12.0, 12.0, 0.65), (4.0, 4.0, 0.35)))
        speck = (rng.random((n, n)) > 0.992).astype(np.float64)
        speck = _periodic_blur(speck, 0.6, 0.6)
        return 0.55 * glaze - 0.45 * speck, 0.7 * glaze + 0.3 * speck, 0.8 * glaze, 0.055, 0.06, 0.40
    if pattern == "organic":
        mottle = _fbm(rng, n, ((14.0, 14.0, 0.55), (5.0, 5.0, 0.45)))
        pores = _fbm(rng, n, ((1.1, 1.1, 1.0),))
        return 0.75 * mottle + 0.25 * pores, 0.5 * mottle + 0.5 * pores, 0.35 * mottle + 0.65 * pores, 0.08, 0.07, 0.22
    if pattern == "leather":
        # Pebbled elastomer / camera grip grain
        pebble = np.abs(_fbm(rng, n, ((2.2, 2.2, 0.75), (1.0, 1.0, 0.25))))
        pebble = (pebble - pebble.mean()) / max(float(pebble.std()), 1e-6)
        macro = _fbm(rng, n, ((10.0, 10.0, 1.0),))
        h = 0.82 * pebble + 0.18 * macro
        return 0.5 * pebble + 0.5 * macro, -0.6 * pebble + 0.4 * macro, h, 0.065, 0.09, 1.25
    # Default: `beadblast` — satin anodized metal / matte soft-touch shell
    fine = _fbm(rng, n, ((0.85, 0.85, 0.65), (2.5, 2.5, 0.35)))
    macro = _fbm(rng, n, ((12.0, 12.0, 1.0),))
    return 0.55 * fine + 0.45 * macro, 0.70 * fine + 0.30 * macro, fine, 0.035, 0.05, 0.35


def generate_pbr_maps(
    out_dir: Path,
    stem: str,
    *,
    pattern: str,
    diffuse_lin: tuple[float, float, float],
    roughness: float,
    grain: float = 1.0,
    size: int = DEFAULT_SIZE,
) -> dict[str, Path]:
    """Generate (or reuse cached) deterministic tileable `albedo`, `rough`, `normal` PNGs under `out_dir`."""
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    key = f"{pattern}:{diffuse_lin[0]:.4f},{diffuse_lin[1]:.4f},{diffuse_lin[2]:.4f}:{roughness:.4f}:{grain:.3f}:{size}"
    h8 = hashlib.sha256(f"{stem}:{key}".encode()).hexdigest()[:8]
    paths = {
        "albedo": out_dir / f"{stem}_{h8}_albedo.png",
        "rough": out_dir / f"{stem}_{h8}_rough.png",
        "normal": out_dir / f"{stem}_{h8}_normal.png",
    }
    if all(p.is_file() for p in paths.values()):
        return paths

    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    alb_f, rgh_f, height, alb_amp, rgh_amp, norm_s = _pattern_fields(pattern, rng, size)
    g = max(0.25, float(grain))

    # Albedo PNG (sRGB): modulate around linear base RGB with gentle variation so dark materials stay legible
    base = np.array(diffuse_lin, dtype=np.float64)[None, None, :]
    lum = max(0.04, float(0.2126 * base[0, 0, 0] + 0.7152 * base[0, 0, 1] + 0.0722 * base[0, 0, 2]))
    # Multiplicative + slight additive lift for near-black materials (like Wuji2 fabric glove) so weave stays legible
    scale_mod = 1.0 + np.clip(alb_f * (alb_amp * g), -0.35, 0.35)[..., None]
    add_mod = (alb_f * (alb_amp * 0.14 * g * min(1.0, 0.12 / lum)))[..., None]
    alb_lin = np.clip(base * scale_mod + add_mod, 0.004, 0.98)
    if pattern == "wood":
        # Subtle warm amber-brown hue shift across wood rings
        tint = np.array([1.03, 0.99, 0.93])[None, None, :]
        alb_lin = np.clip(alb_lin * (1.0 + 0.06 * alb_f[..., None] * (tint - 1.0)), 0.004, 0.98)
    alb_u8 = np.clip(np.round(_lin_to_srgb(alb_lin) * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(alb_u8).save(paths["albedo"])

    # Roughness PNG (raw linear L)
    rgh_arr = np.clip(float(roughness) + rgh_f * (rgh_amp * g), 0.06, 0.97)
    Image.fromarray(np.round(rgh_arr * 255.0).astype(np.uint8)).save(paths["rough"])

    # Normal PNG (tangent-space RGB)
    Image.fromarray(_height_to_normal(height, norm_s * g)).save(paths["normal"])
    return paths


def default_cache_dir(subdir: str = "dexengine_v06_pbr_tex") -> Path:
    d = Path(tempfile.gettempdir()) / subdir
    d.mkdir(parents=True, exist_ok=True)
    return d


def bind_triplanar_pbr_inputs(
    sh,
    *,
    diffuse_lin: tuple[float, float, float],
    metallic: float,
    roughness: float,
    specular: float | None,
    albedo_path: str,
    rough_path: str,
    normal_path: str,
    tex_scale: float = 28.0,
    bump_factor: float = 0.65,
) -> None:
    """Populate OmniPBR shader inputs with 3-channel object-space triplanar PBR maps + matching scalar fallback."""
    from pxr import Gf, Sdf

    sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse_lin))
    sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))
    sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(float(metallic))
    sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(roughness))
    if specular is not None:
        sh.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(float(specular))
    sh.CreateInput("project_uvw", Sdf.ValueTypeNames.Bool).Set(True)
    sh.CreateInput("world_or_object", Sdf.ValueTypeNames.Bool).Set(False)
    sh.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(float(tex_scale), float(tex_scale)))

    alb = sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset)
    alb.Set(Sdf.AssetPath(albedo_path))
    alb.GetAttr().SetMetadata("colorSpace", "sRGB")

    rgh = sh.CreateInput("reflectionroughness_texture", Sdf.ValueTypeNames.Asset)
    rgh.Set(Sdf.AssetPath(rough_path))
    rgh.GetAttr().SetMetadata("colorSpace", "raw")
    sh.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(1.0)

    nrm = sh.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset)
    nrm.Set(Sdf.AssetPath(normal_path))
    nrm.GetAttr().SetMetadata("colorSpace", "raw")
    sh.CreateInput("bump_factor", Sdf.ValueTypeNames.Float).Set(float(bump_factor))
