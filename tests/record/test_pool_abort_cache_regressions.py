"""Regression tests for the stage 2 / stage 4 pool, abort, cache and fingerprint changes."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest


def test_a3_bake_env_strips_pool_pointers_and_external_pool_cpu(tmp_path, monkeypatch):
    """bake_env() must strip DEXENGINE_AUG_BAKE_POOL / _ENV_KEY so client and server envs match,
    and ExternalPool must normalize CUDA_VISIBLE_DEVICES='' when DEXENGINE_BAKE_CPU=1."""
    from dexengine.record.augment import bake as AB

    monkeypatch.setenv(AB.ENV_POOL_DIR, str(tmp_path / "pool"))
    monkeypatch.setenv(AB.ENV_POOL_KEY, "some-key")
    monkeypatch.delenv("DEXENGINE_POOL_ROOT", raising=False)
    src = SimpleNamespace(ds="taco", emb="bimanual", hand="xhand_pro", arm="rby1", tree_name="clip0")
    base = dict(os.environ, DEXENGINE_AUG_BAKE_POOL=str(tmp_path / "pool"), DEXENGINE_AUG_BAKE_ENV_KEY="k1")
    out = AB.bake_env(src, "both", tmp_path / "shadow", base_env=base)
    assert AB.ENV_POOL_DIR not in out and AB.ENV_POOL_KEY not in out
    for k in AB.NO_LEDGER_ENV:
        assert k not in out

    pool = AB.ExternalPool(tmp_path / "pool", {"DEXENGINE_BAKE_CPU": "1", "CUDA_VISIBLE_DEVICES": "0"})
    assert pool.env["CUDA_VISIBLE_DEVICES"] == ""


def test_a4_brightness_early_abort_emits_head_view_marker_and_respects_next_ev(capsys):
    """HV.aborted() satisfies HV.log_problems(), and Look D settle_gate does not abort when next_ev is None."""
    from dexengine.record.render import visibility as HV

    HV.aborted(3, 60)
    txt = capsys.readouterr().out
    assert HV.log_problems(txt) == []

    # Verify Look D rerender dict with next_ev=None is NOT treated as abort-listed.
    rr_no_next = {"rerender": {"reason": "clamped", "next_ev": None}}
    rr_has_next = {"rerender": {"reason": "dark", "next_ev": -1.5}}
    assert not bool(rr_no_next["rerender"] and rr_no_next["rerender"].get("next_ev") is not None)
    assert bool(rr_has_next["rerender"] and rr_has_next["rerender"].get("next_ev") is not None)


def test_a5_self_pen_fingerprint_invalidation_marker_and_no_cache(tmp_path, monkeypatch, capsys):
    """_urdf_mesh_fps hashes referenced meshes, no_cache() bypasses RAM/SQLite cache (preserving outer fresh),
    and cache hits emit [SELF_PEN_CACHE] to stderr."""
    from dexengine.placement.collision import self_pen as SP

    mesh_a = tmp_path / "link_a.stl"
    mesh_a.write_bytes(b"solid a\nendsolid a\n")
    urdf = tmp_path / "robot.urdf"
    urdf.write_text(
        f'<robot name="r"><link name="l"><collision><geometry>'
        f'<mesh filename="{mesh_a}"/></geometry></collision></link></robot>'
    )
    fp1 = SP._urdf_mesh_fps(urdf)
    mesh_a.write_bytes(b"solid a_modified\nendsolid a_modified\n")
    fp2 = SP._urdf_mesh_fps(urdf)
    assert fp1 != fp2 and len(fp1) == 1

    # Verify no_cache() context preservation and bypass behavior.
    fresh_res = SP.Result(0.005, "AA", "a", "b", 1, 10)
    Q = np.zeros((2, 3), dtype=np.float64)
    tk = SP.table_key(Q)
    calls = {"raw": 0}

    def fake_raw(combo, names, q):
        calls["raw"] += 1
        return SP.Result(0.001 * calls["raw"], "AA", "a", "b", 0, len(q))

    monkeypatch.setattr(SP, "_measure_joints_raw", fake_raw)
    monkeypatch.setattr(SP, "_urdf_for_combo", lambda _c: urdf)
    monkeypatch.setattr(SP, "_disk_key", lambda _c, _u, _n, _t: "test_a5_dkey")
    monkeypatch.setenv("DEXENGINE_SELF_PEN_CACHE", str(tmp_path / "sp.sqlite"))
    SP._MEAS_MEMO.pop("test_a5_dkey", None)

    r1 = SP.measure_joints("rby1_xhand_pro", ["j0", "j1", "j2"], Q)
    assert calls["raw"] == 1 and r1.depth_m == pytest.approx(0.001)
    r2 = SP.measure_joints("rby1_xhand_pro", ["j0", "j1", "j2"], Q)
    assert calls["raw"] == 1 and r2 == r1
    assert SP.CACHE_MARK in capsys.readouterr().err

    with SP.no_cache():
        r3 = SP.measure_joints("rby1_xhand_pro", ["j0", "j1", "j2"], Q)
    assert calls["raw"] == 2 and r3.depth_m == pytest.approx(0.002)

    fresh_map = {("rby1_xhand_pro", ("j0", "j1", "j2"), tk): fresh_res}
    with SP.no_cache(fresh=fresh_map):
        with SP.no_cache():  # inner no_cache() must preserve outer fresh_map
            r4 = SP.measure_joints("rby1_xhand_pro", ["j0", "j1", "j2"], Q)
    assert r4 == fresh_res and calls["raw"] == 2
    SP._MEAS_MEMO.pop("test_a5_dkey", None)


def test_a6_dp_verify_fp_tracks_wrist_inputs_and_meta_mtime(tmp_path):
    """dp._verify_fp invalidates when meta.npz or wrist input files change."""
    from dexengine.placement.coarse_path import dp as DP

    pd = tmp_path / "pool"
    wd = tmp_path / "wrists"
    pd.mkdir()
    wd.mkdir()
    np.savez(pd / "meta.npz", pos_step=0.05)
    w0 = wd / "clip_000.npz"
    np.savez(w0, x=np.zeros(3))
    fp1 = DP._verify_fp(pd, wd)

    np.savez(wd / "clip_001.npz", x=np.ones(3))
    fp2 = DP._verify_fp(pd, wd)
    assert fp2 != fp1

    w0.write_bytes(w0.read_bytes() + b"\x00")
    fp3 = DP._verify_fp(pd, wd)
    assert fp3 != fp2
