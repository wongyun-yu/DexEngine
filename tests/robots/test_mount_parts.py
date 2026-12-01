"""Render-only mount parts designed in this repository (dexengine.robots.mount_parts)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from dexengine.core import mounts
from dexengine.core.repo import REPO_ROOT
from dexengine.robots import mount_parts as MP


def test_files_and_stated_sha_equal_a_fresh_generation():
    assert MP.problems(REPO_ROOT) == []


def test_a_changed_profile_or_a_changed_file_is_caught(tmp_path, monkeypatch):
    for rel, data in MP.generate().items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(data)
    assert MP.problems(tmp_path) == []
    rel = MP.mesh_rel("rby1", "sharpa_wave", "spacer_band")
    (tmp_path / rel).write_bytes(MP.generate()[rel][:-1] + b"\x01")
    assert any("differs from a fresh generation" in b for b in MP.problems(tmp_path))
    (tmp_path / rel).unlink()
    assert any("no file" in b for b in MP.problems(tmp_path))
    body = MP.PARTS[("rby1", "sharpa_wave")]["spacer_body"]
    monkeypatch.setitem(MP.PARTS[("rby1", "sharpa_wave")], "spacer_body", [(r + 0.001, z) for r, z in body])
    assert any("the mount file states sha256" in b for b in MP.problems(tmp_path))


@pytest.mark.parametrize("pair", sorted(MP.PARTS))
def test_every_part_is_a_closed_ring_inside_its_mount_clearance(pair):
    spec = mounts.MOUNT_REGISTRY[pair]
    declared = {p.name: p for p in spec.render_visual_parts}
    assert set(declared) == set(MP.PARTS[pair])
    hand_root_z = min(spec.ee_to_wrist_offset_for(s)[2] for s in ("right", "left"))
    for name, profile in MP.PARTS[pair].items():
        part = declared[name]
        assert part.mesh == MP.mesh_rel(*pair, name)
        assert hashlib.sha256((REPO_ROOT / part.mesh).read_bytes()).hexdigest() == part.mesh_sha256
        # one pose serves both sides: only an unrotated solid of revolution on the mount axis fits both
        assert tuple(part.ee_to_part_quat) == (1.0, 0.0, 0.0, 0.0) and tuple(part.part_to_mesh_pos) == (0.0, 0.0, 0.0)
        assert tuple(part.ee_to_part_pos[:2]) == (0.0, 0.0)
        verts, tris = MP.revolve(profile)
        assert verts[:, 2].max() <= 1e-9  # nothing above the arm flange face (the part frame's z = 0)
        assert part.ee_to_part_pos[2] + verts[:, 2].min() >= hand_root_z - 1e-9  # nothing beyond the hand root
        # closed surface: every edge is shared by exactly two triangles, in opposite directions
        edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        fwd = {tuple(e) for e in edges.tolist()}
        assert len(fwd) == len(edges) and all((b, a) in fwd for a, b in fwd)


def test_a_clockwise_profile_is_refused():
    with pytest.raises(ValueError, match="counter-clockwise"):
        MP.revolve([(0.02, 0.0), (0.03, 0.0), (0.03, -0.01), (0.02, -0.01)])
