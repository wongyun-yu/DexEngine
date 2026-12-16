"""Render-only mount parts designed in this repository (numpy only).

Some hands meet the arm with a clearance for which the hand's maker publishes no part. The render body then shows an
empty gap between the arm flange and the hand. A part listed here fills such a gap **in the render only**: it is drawn
through the mount's ``render_visual_parts`` (``dexengine.core.mounts.RenderVisualPart``), so it has no collider, no mass
and no joint, and no training condition changes. These are drawings, not measurements of a real part.

Every part is a solid of revolution about the mount axis — the one pose of a render part serves every side of the arm,
and the arm faces of the two sides mirror each other, so only a rotationally symmetric shape fits both. A part is a
closed profile ``[(radius_m, z_m), ...]`` in its part frame (z = 0 on the arm flange face, the hand towards −z); the
mesh file is a binary STL in metres, written with coordinates rounded to 0.1 µm and zero normals so that the bytes do
not depend on the machine. The mount file states each mesh's sha256; ``--check`` and the test compare a fresh
generation with the file and with that statement.

  python3 -m dexengine.robots.mount_parts --write     # (re)write every mesh file
  python3 -m dexengine.robots.mount_parts --check     # files and stated sha256 equal a fresh generation
"""

from __future__ import annotations

import argparse
import hashlib
import struct
from pathlib import Path

import numpy as np

MARK = "[MOUNT_PARTS]"
SEGMENTS = 128
ROUND_DECIMALS = 7  # 0.1 µm
ASSET_DIR = "assets/robots/mounts"

#: (arm, hand) -> {part name: closed profile [(radius, z)], counter-clockwise in the (radius, z) plane}.
#: rby1 + sharpa_wave: the mount's 16 mm clearance between the arm flange face (Ø63, Ø61 at its chamfered edge) and the
#: hand's flange. A ring: the bore (Ø34) clears the hand flange's Ø31.5 pilot boss, which stands 2 mm into the gap. The
#: lower collar narrows to Ø56.4, the narrowest width of the hand flange's lobed outline, so nothing overhangs it.
#: The band is a thin ring seated in the body's waist, drawn in its own colour.
PARTS: dict[tuple[str, str], dict[str, list[tuple[float, float]]]] = {
    ("rby1", "sharpa_wave"): {
        "spacer_body": [
            (0.0170, 0.0000),
            (0.0170, -0.0160),
            (0.0282, -0.0160),
            (0.0300, -0.0150),
            (0.0300, -0.0115),
            (0.0292, -0.0100),
            (0.0292, -0.0065),
            (0.0315, -0.0045),
            (0.0315, -0.0010),
            (0.0305, 0.0000),
        ],
        "spacer_band": [
            (0.0288, -0.0072),
            (0.0288, -0.0093),
            (0.0302, -0.0093),
            (0.0302, -0.0072),
        ],
    },
    # g2_crsb + sharpa_wave: 16 mm solid-of-revolution wrist adapter from the measured ROKAE CRS-B arm_{l,r}_link7
    # flange face (OD 63.0 mm, chamfered edge OD 61.0 mm at z=0) tapering smoothly to Sharpa Wave's OD 56.4 mm lobed
    # collar at z=-16.0 mm, bore OD 34.0 mm clearing Sharpa's OD 31.5 mm pilot boss.
    ("g2_crsb", "sharpa_wave"): {
        "spacer_body": [
            (0.0170, 0.0000),
            (0.0170, -0.0160),
            (0.0282, -0.0160),
            (0.0300, -0.0150),
            (0.0300, -0.0115),
            (0.0292, -0.0100),
            (0.0292, -0.0065),
            (0.0315, -0.0045),
            (0.0315, -0.0010),
            (0.0305, 0.0000),
        ],
        "spacer_band": [
            (0.0288, -0.0072),
            (0.0288, -0.0093),
            (0.0302, -0.0093),
            (0.0302, -0.0072),
        ],
    },
    # g2_crsb + wuji2: 5.6 mm solid-of-revolution adapter collar filling the exact gap between G2's ROKAE CRS-B flange
    # face (x=90.000 mm, OD 63.0 mm / chamfer OD 61.0 mm) and Wuji2's integrated mount_flange.STL flat face
    # (x=95.600 mm, 60.0 x 60.0 mm -> inscribed OD 60.0 mm) under Agibot's official 34.1 mm flange-to-palm offset.
    ("g2_crsb", "wuji2"): {
        "adapter_body": [
            (0.0170, 0.0000),
            (0.0170, -0.0056),
            (0.0298, -0.0056),
            (0.0300, -0.0048),
            (0.0300, -0.0038),
            (0.0294, -0.0036),
            (0.0294, -0.0020),
            (0.0315, -0.0014),
            (0.0315, -0.0006),
            (0.0305, 0.0000),
        ],
        "adapter_band": [
            (0.0292, -0.0022),
            (0.0292, -0.0034),
            (0.0304, -0.0034),
            (0.0304, -0.0022),
        ],
    },
}


def revolve(profile: list[tuple[float, float]], segments: int = SEGMENTS) -> tuple[np.ndarray, np.ndarray]:
    """(vertices (N, 3), triangles (M, 3)) of the closed profile turned about z. The profile is counter-clockwise in the
    (radius, z) plane and stays off the axis, so the surface is a closed torus-like shell with outward normals."""
    prof = np.asarray(profile, dtype=np.float64)
    if prof.ndim != 2 or prof.shape[1] != 2 or len(prof) < 3 or (prof[:, 0] <= 0).any():
        raise ValueError(f"{MARK} a profile is at least three (radius > 0, z) points")
    area2 = float(np.sum(prof[:, 0] * np.roll(prof[:, 1], -1) - np.roll(prof[:, 0], -1) * prof[:, 1]))
    if area2 <= 0:
        raise ValueError(f"{MARK} the profile must run counter-clockwise in the (radius, z) plane")
    ang = 2.0 * np.pi * np.arange(segments) / segments
    ring = np.stack([np.cos(ang), np.sin(ang)], axis=1)  # (S, 2)
    verts = np.concatenate(
        [np.concatenate([ring * r, np.full((segments, 1), z)], axis=1) for r, z in prof], axis=0
    )  # point k of the profile at angle j -> row k * S + j
    n = len(prof)
    tris = []
    for k in range(n):
        k2 = (k + 1) % n
        for j in range(segments):
            j2 = (j + 1) % segments
            a, b, c, d = k * segments + j, k * segments + j2, k2 * segments + j2, k2 * segments + j
            tris += [(a, b, c), (a, c, d)]
    return np.round(verts, ROUND_DECIMALS), np.asarray(tris, dtype=np.int64)


def stl_bytes(verts: np.ndarray, tris: np.ndarray) -> bytes:
    """Binary STL (little-endian float32, zero normals, zero attribute words, a fixed 80-byte header)."""
    out = [b"dexengine mount part (metres)".ljust(80, b" "), struct.pack("<I", len(tris))]
    v32 = verts.astype("<f4")
    zero = struct.pack("<3f", 0.0, 0.0, 0.0)
    for t in tris:
        out += [zero, v32[t].tobytes(), b"\x00\x00"]
    return b"".join(out)


def mesh_rel(arm: str, hand: str, name: str) -> str:
    """Repository-relative path of a part's mesh file (the value the mount file states as ``mesh``)."""
    return f"{ASSET_DIR}/{arm}+{hand}/{name}.stl"


def generate() -> dict[str, bytes]:
    """{repository-relative mesh path: file bytes} of every part."""
    return {
        mesh_rel(arm, hand, name): stl_bytes(*revolve(profile))
        for (arm, hand), parts in PARTS.items()
        for name, profile in parts.items()
    }


def problems(root: Path) -> list[str]:
    """What differs between a fresh generation, the files under ``root`` and the sha256 the mount files state."""
    from dexengine.core import mounts  # noqa: PLC0415 — the spec registry, imported where used

    stated = {
        p.mesh: p.mesh_sha256 for (arm, hand) in PARTS for p in mounts.MOUNT_REGISTRY[(arm, hand)].render_visual_parts
    }
    bad = []
    for rel, data in generate().items():
        sha = hashlib.sha256(data).hexdigest()
        f = root / rel
        if not f.is_file():
            bad.append(f"{rel}: no file (run --write)")
        elif hashlib.sha256(f.read_bytes()).hexdigest() != sha:
            bad.append(f"{rel}: the file differs from a fresh generation")
        if stated.get(rel) != sha:
            bad.append(f"{rel}: the mount file states sha256 {stated.get(rel)!r}, the generation gives {sha}")
    return bad


def main(argv=None) -> int:
    from dexengine.core.repo import REPO_ROOT  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true", help="write every mesh file and print its sha256")
    g.add_argument("--check", action="store_true", help="files and stated sha256 equal a fresh generation")
    a = ap.parse_args(argv)
    if a.write:
        for rel, data in generate().items():
            f = REPO_ROOT / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
            print(f"{MARK} wrote {rel} {len(data)} bytes sha256 {hashlib.sha256(data).hexdigest()}", flush=True)
        return 0
    bad = problems(REPO_ROOT)
    for b in bad:
        print(f"{MARK} {b}", flush=True)
    print(f"{MARK} check: {len(generate())} mesh file(s), {len(bad)} problem(s)", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
