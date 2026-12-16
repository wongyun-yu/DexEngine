"""Deterministic procedural PNG textures for the v0.7 40-scene real-world deployment library.

Generates 17 reusable local PNGs (zero external downloads, atomic disk cache):
  - 4 sunlit sky gradients with realistic cirrus/cumulus clouds (`sky_clear`, `sky_bright_garden`, `sky_golden`,
    `sky_industrial`)
  - 3 perforated pegboards (`pegboard_dark`, `pegboard_steel`, `pegboard_wood`)
  - Safety hazard striping, 8x6 calibration checkerboard, dark telemetry & bright medical monitors, engineering
    whiteboard, 3 minimalist framed artworks, shoji washi paper, corrugated steel, striped market awning, and dappled
    organic garden foliage.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

PROC_TEX_NAMES: tuple[str, ...] = (
    "sky_clear",
    "sky_bright_garden",
    "sky_golden",
    "sky_industrial",
    "pegboard_dark",
    "pegboard_steel",
    "pegboard_wood",
    "hazard_stripes",
    "checkerboard_calib",
    "monitor_telemetry",
    "monitor_medical",
    "whiteboard_lab",
    "art_bauhaus_warm",
    "art_botanical_sage",
    "art_modern_horizon",
    "shoji_washi",
    "corrugated_steel",
    "awning_terracotta",
    "foliage_hedge",
)


def _atomic_save(path: Path, img) -> str:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.png")
    img.save(tmp, format="PNG")
    os.replace(tmp, path)
    return str(path)


def _make_sky_img(
    bot_rgb: tuple[int, int, int],
    mid_rgb: tuple[int, int, int],
    top_rgb: tuple[int, int, int],
    *,
    cloud_strength: float,
    seed: int,
):
    import numpy as np
    from PIL import Image

    w, h = 512, 256
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    col = np.zeros((h, w, 3), dtype=np.float32)
    t_up = np.clip(y / 0.68, 0.0, 1.0)
    t_lo = np.clip((y - 0.68) / 0.32, 0.0, 1.0)
    for ch in range(3):
        upper = top_rgb[ch] * (1.0 - t_up) + mid_rgb[ch] * t_up
        lower = mid_rgb[ch] * (1.0 - t_lo) + bot_rgb[ch] * t_lo
        col[..., ch] = np.where(y < 0.68, upper, lower)
    rng = np.random.default_rng(seed)
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    clouds = np.zeros((h, w), dtype=np.float32)
    for _ in range(22):
        cx, cy = float(rng.uniform(0.04, 0.96)), float(rng.uniform(0.36, 0.76))
        rx, ry = float(rng.uniform(0.05, 0.18)), float(rng.uniform(0.018, 0.055))
        amp = float(rng.uniform(0.24, 0.58))
        clouds += amp * np.exp(-(((xx - cx) / rx) ** 2 + ((y - cy) / ry) ** 2) * 1.5)
    clouds = np.clip(clouds * cloud_strength, 0.0, 0.62)[..., None]
    cloud_col = np.array([252.0, 251.0, 248.0], dtype=np.float32)
    col = col * (1.0 - clouds) + cloud_col * clouds
    return Image.fromarray(np.clip(col, 0, 255).astype(np.uint8))


def _make_pegboard_img(bg: tuple[int, int, int], hole: tuple[int, int, int], rim: tuple[int, int, int]):
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (256, 256), bg)
    dr = ImageDraw.Draw(im)
    step = 16
    for yy in range(step // 2, 256, step):
        for xx in range(step // 2, 256, step):
            dr.ellipse((xx - 4, yy - 4, xx + 4, yy + 4), fill=rim)
            dr.ellipse((xx - 3, yy - 3, xx + 3, yy + 3), fill=hole)
    return im


def _make_hazard_img():
    import numpy as np
    from PIL import Image

    yy, xx = np.mgrid[0:256, 0:256]
    stripe = ((xx + yy) // 32) % 2
    haz = np.where(stripe[..., None] == 0, np.array([232, 184, 34], np.uint8), np.array([34, 36, 38], np.uint8))
    return Image.fromarray(haz)


def _make_checkerboard_img():
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (512, 384), (244, 244, 242))
    dr = ImageDraw.Draw(im)
    pad_x, pad_y, sq = 48, 36, 52
    for r in range(6):
        for c in range(8):
            if (r + c) % 2 == 0:
                x0, y0 = pad_x + c * sq, pad_y + r * sq
                dr.rectangle((x0, y0, x0 + sq - 1, y0 + sq - 1), fill=(26, 28, 30))
    return im


def _make_telemetry_monitor_img():
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (512, 320), (22, 28, 36))
    dr = ImageDraw.Draw(im)
    dr.rectangle((0, 0, 511, 28), fill=(32, 42, 54))
    dr.rectangle((14, 9, 92, 19), fill=(72, 178, 224))
    dr.rectangle((108, 9, 170, 19), fill=(116, 134, 152))
    dr.rectangle((16, 42, 320, 298), fill=(16, 22, 29), outline=(52, 68, 86), width=2)
    for gx in range(48, 320, 38):
        dr.line((gx, 44, gx, 296), fill=(28, 38, 48), width=1)
    for gy in range(74, 298, 38):
        dr.line((18, gy, 318, gy), fill=(28, 38, 48), width=1)
    pts1 = [(28 + i * 24, int(190 - 52 * math.sin(i * 0.45) - i * 4)) for i in range(12)]
    pts2 = [(28 + i * 24, int(235 - 38 * math.cos(i * 0.40) - i * 2)) for i in range(12)]
    dr.line(pts1, fill=(64, 206, 186), width=4)
    dr.line(pts2, fill=(238, 158, 64), width=3)
    dr.rectangle((336, 42, 496, 298), fill=(18, 24, 32), outline=(52, 68, 86), width=2)
    bars = (
        (0.78, (64, 206, 186)),
        (0.62, (86, 168, 236)),
        (0.85, (238, 158, 64)),
        (0.48, (124, 212, 138)),
        (0.72, (86, 168, 236)),
        (0.91, (64, 206, 186)),
    )
    for k, (frac, col) in enumerate(bars):
        by = 62 + k * 36
        dr.rectangle((352, by, 480, by + 16), fill=(32, 42, 54))
        dr.rectangle((352, by, int(352 + 128 * frac), by + 16), fill=col)
    return im


def _make_medical_monitor_img():
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (512, 320), (236, 244, 246))
    dr = ImageDraw.Draw(im)
    dr.rectangle((0, 0, 511, 34), fill=(36, 118, 138))
    dr.rectangle((18, 50, 310, 298), fill=(248, 252, 252), outline=(182, 206, 214), width=2)
    pts = [(28 + i * 24, int(180 + 46 * math.sin(i * 0.72))) for i in range(12)]
    dr.line(pts, fill=(36, 148, 162), width=4)
    dr.rectangle((328, 50, 494, 298), fill=(248, 252, 252), outline=(182, 206, 214), width=2)
    for k in range(5):
        by = 70 + k * 42
        dr.rectangle((344, by, 478, by + 18), fill=(214, 232, 236))
        dr.rectangle((344, by, 344 + 62 + (k * 17) % 66, by + 18), fill=(48, 152, 168))
    return im


def _make_whiteboard_img():
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (512, 320), (242, 244, 244))
    dr = ImageDraw.Draw(im)
    dr.line((44, 236, 240, 236), fill=(52, 62, 74), width=3)
    dr.line((44, 236, 44, 72), fill=(52, 62, 74), width=3)
    dr.line([(54, 218), (96, 150), (146, 128), (192, 92), (232, 84)], fill=(42, 112, 192), width=4)
    dr.ellipse((286, 72, 366, 152), outline=(196, 72, 58), width=4)
    dr.rectangle((394, 74, 474, 142), outline=(48, 146, 98), width=4)
    dr.line((366, 112, 394, 112), fill=(58, 66, 76), width=3)
    notes = ((288, 190, (248, 224, 112)), (356, 196, (172, 224, 246)), (424, 186, (246, 186, 168)))
    for sx, sy, col in notes:
        dr.rectangle((sx, sy, sx + 54, sy + 54), fill=col, outline=(188, 188, 184), width=1)
    return im


def _make_art_img(kind: str):
    from PIL import Image, ImageDraw

    if kind == "art_bauhaus_warm":
        im = Image.new("RGB", (384, 512), (236, 229, 218))
        dr = ImageDraw.Draw(im)
        dr.pieslice((54, 88, 330, 364), 180, 360, fill=(196, 118, 78))
        dr.rectangle((54, 236, 206, 424), fill=(46, 52, 58))
        dr.ellipse((196, 276, 330, 410), fill=(214, 188, 148))
        return im
    if kind == "art_botanical_sage":
        im = Image.new("RGB", (384, 512), (238, 236, 228))
        dr = ImageDraw.Draw(im)
        dr.rectangle((48, 54, 336, 270), fill=(122, 142, 124))
        dr.ellipse((92, 190, 292, 390), fill=(216, 206, 188))
        dr.line((192, 92, 192, 434), fill=(68, 76, 66), width=5)
        return im
    im = Image.new("RGB", (512, 384), (242, 236, 224))
    dr = ImageDraw.Draw(im)
    dr.rectangle((38, 42, 260, 340), fill=(184, 162, 134))
    dr.ellipse((202, 74, 462, 334), fill=(68, 92, 116))
    dr.rectangle((296, 206, 474, 340), fill=(218, 178, 112))
    return im


def _make_shoji_corrugated_awning(kind: str):
    import numpy as np
    from PIL import Image

    if kind == "shoji_washi":
        rng = np.random.default_rng(7)
        base = np.full((256, 256, 3), [248, 243, 230], dtype=np.float32)
        return Image.fromarray(np.clip(base + rng.normal(0.0, 3.5, (256, 256, 1)), 0, 255).astype(np.uint8))
    if kind == "corrugated_steel":
        xx = np.linspace(0, 16 * math.pi, 256, dtype=np.float32)[None, :]
        col = 158.0 + 34.0 * (0.5 + 0.5 * np.sin(xx))
        arr = np.repeat(np.repeat(col, 256, axis=0)[..., None], 3, axis=2)
        arr[..., 0] *= 0.97
        arr[..., 2] *= 1.03
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    xx = np.arange(256)[None, :]
    st = (xx // 32) % 2
    awn = np.where(st[..., None] == 0, np.array([242, 235, 220], np.uint8), np.array([178, 88, 62], np.uint8))
    return Image.fromarray(np.repeat(awn, 256, axis=0))


def _make_foliage_img():
    import numpy as np
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(88)
    h, w = 256, 256
    fol = np.zeros((h, w, 3), dtype=np.float32)
    fol[..., 0] = 44.0 + rng.normal(0, 12, (h, w))
    fol[..., 1] = 86.0 + rng.normal(0, 20, (h, w))
    fol[..., 2] = 36.0 + rng.normal(0, 10, (h, w))
    im = Image.fromarray(np.clip(fol, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    for _ in range(900):
        lx, ly = int(rng.integers(0, w)), int(rng.integers(0, h))
        rx, ry = int(rng.integers(3, 10)), int(rng.integers(2, 7))
        g = int(rng.integers(58, 128))
        dr.ellipse(
            (lx - rx, ly - ry, lx + rx, ly + ry),
            fill=(int(g * rng.uniform(0.42, 0.62)), g, int(g * rng.uniform(0.32, 0.48))),
        )
    return im


def _build_one(name: str):
    skies = {
        "sky_clear": ((236, 242, 246), (146, 198, 238), (74, 146, 218), 0.28, 11),
        "sky_bright_garden": ((240, 246, 238), (176, 216, 242), (108, 174, 228), 0.34, 22),
        "sky_golden": ((252, 224, 190), (190, 206, 228), (94, 144, 206), 0.24, 33),
        "sky_industrial": ((230, 236, 240), (172, 202, 226), (112, 162, 210), 0.36, 44),
    }
    if name in skies:
        b, m, t, cs, sd = skies[name]
        return _make_sky_img(b, m, t, cloud_strength=cs, seed=sd)
    pegs = {
        "pegboard_dark": ((58, 62, 68), (22, 24, 28), (76, 82, 90)),
        "pegboard_steel": ((184, 189, 194), (62, 66, 72), (206, 210, 214)),
        "pegboard_wood": ((196, 158, 114), (74, 52, 34), (212, 176, 134)),
    }
    if name in pegs:
        return _make_pegboard_img(*pegs[name])
    dispatch = {
        "hazard_stripes": _make_hazard_img,
        "checkerboard_calib": _make_checkerboard_img,
        "monitor_telemetry": _make_telemetry_monitor_img,
        "monitor_medical": _make_medical_monitor_img,
        "whiteboard_lab": _make_whiteboard_img,
        "art_bauhaus_warm": lambda: _make_art_img("art_bauhaus_warm"),
        "art_botanical_sage": lambda: _make_art_img("art_botanical_sage"),
        "art_modern_horizon": lambda: _make_art_img("art_modern_horizon"),
        "shoji_washi": lambda: _make_shoji_corrugated_awning("shoji_washi"),
        "corrugated_steel": lambda: _make_shoji_corrugated_awning("corrugated_steel"),
        "awning_terracotta": lambda: _make_shoji_corrugated_awning("awning_terracotta"),
        "foliage_hedge": _make_foliage_img,
    }
    return dispatch[name]()


def ensure_proc_textures(cache_dir: Path | None = None, *, force: bool = False) -> dict[str, str]:
    """Ensure all 19 procedural room PNGs exist on disk and return `{name: path_str}`."""
    if cache_dir is not None:
        out_dir = Path(cache_dir)
    else:
        from dexengine.record.looks import pbr_tex as PT

        out_dir = PT.default_cache_dir("dexengine_v07_room_proc_tex")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for name in PROC_TEX_NAMES:
        fp = out_dir / f"{name}.png"
        if force or not fp.is_file():
            _atomic_save(fp, _build_one(name))
        paths[name] = str(fp)
    return paths
