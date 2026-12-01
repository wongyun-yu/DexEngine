"""Depth codec (render.writer): thread rule, byte stability, the
priority and level of the compression command, and the CODEC record that lands in info.json."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from dexengine.record.render import writer as CW

pytestmark = pytest.mark.skipif(
    shutil.which("zstd") is None or shutil.which("nice") is None, reason="zstd and nice binaries are needed"
)


def _depth() -> np.ndarray:
    rng = np.random.default_rng(42)
    return (rng.integers(300, 1500, size=(6, 120, 160)) * (rng.random((6, 120, 160)) > 0.1)).astype(np.uint16)


def test_thread_rule_half_the_cores_capped():
    want = {1: 1, 2: 1, 4: 2, 8: 4, 16: 8, 64: 8}
    assert {n: CW.zstd_threads(n) for n in want} == want


def test_thread_count_does_not_change_bytes(tmp_path, monkeypatch):
    depth, got = _depth(), {}
    for t in (1, 8):
        monkeypatch.setattr(CW, "zstd_threads", lambda cores=None, t=t: t)
        p = tmp_path / f"t{t}{CW.EXT}"
        CW.write(p, depth)
        got[t] = p.read_bytes()
        assert np.array_equal(CW.read(p), depth)
    assert got[1] == got[8]


def test_command_is_niced_with_one_level(tmp_path, monkeypatch):
    seen, real = [], CW.subprocess.run

    def spy(argv, *a, **k):
        seen.append(list(argv))
        return real(argv, *a, **k)

    monkeypatch.setattr(CW.subprocess, "run", spy)
    CW.write(tmp_path / f"n{CW.EXT}", _depth())
    argv = seen[0]
    assert Path(argv[0]).name == "nice" and argv[1:3] == ["-n", str(CW.ZSTD_NICE)]
    assert Path(argv[3]).name == "zstd"
    assert [a for a in argv if a[:1] == "-" and a[1:].isdigit()] == [f"-{CW.ZSTD_LEVEL}"]
    assert CW.CODEC["compression"] == f"zstd -{CW.ZSTD_LEVEL}"


def test_stream_zstd_is_byte_identical_to_batch_write_and_abort_cleans_up(tmp_path):
    """Streaming zstd writes the exact same SHA-256 bytes as batch write(), and abort leaves no file behind."""
    depth = _depth()
    p_batch = tmp_path / f"batch{CW.EXT}"
    p_stream = tmp_path / f"stream{CW.EXT}"
    info_b = CW.write(p_batch, depth)

    zs = CW._open_zstd_stream(p_stream, depth.shape)
    for i in range(depth.shape[0]):
        zs.write_frame(np.ascontiguousarray(depth[i], dtype=np.uint16))
    info_s = zs.finish()
    assert p_stream.read_bytes() == p_batch.read_bytes()
    assert info_s == info_b
    assert np.array_equal(CW.read(p_stream), depth)

    p_abort = tmp_path / f"abort{CW.EXT}"
    za = CW._open_zstd_stream(p_abort, depth.shape)
    za.write_frame(np.ascontiguousarray(depth[0], dtype=np.uint16))
    za.abort()
    assert not p_abort.exists() and not za.tmp.exists()


def test_episode_writer_short_frame_count_reaps_zstd_child_and_tmp(tmp_path, monkeypatch):
    """A failure inside _stream (e.g. frames != plan) must terminate the zstd child and remove its .tmp file."""
    import sys
    import types

    class _FakeMp4:
        def append_data(self, _img):
            pass

        def close(self):
            pass

    spawned = []
    real_open = CW._open_zstd_stream

    def spy_open(*args, **kwargs):
        zs = real_open(*args, **kwargs)
        spawned.append(zs)
        return zs

    fake_imageio = types.ModuleType("imageio")
    fake_imageio.get_writer = lambda *a, **k: _FakeMp4()
    monkeypatch.setitem(sys.modules, "imageio", fake_imageio)
    monkeypatch.setattr(CW.LG, "require", lambda _where: None)
    monkeypatch.setattr(CW, "_open_zstd_stream", spy_open)

    out = tmp_path / "ep"
    w = CW.EpisodeWriter(out, 4, ("egoL",), 30, f"depth{CW.EXT}")
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    depth_m = np.full((64, 64), 0.75, dtype=np.float32)
    for _ in range(3):
        w.add({"egoL": rgb, "depth_m": depth_m})
    w.seal()
    with pytest.raises(SystemExit, match="frames 3 != plan 4"):
        w.wait()
    assert len(spawned) == 1
    assert spawned[0].proc.poll() is not None
    assert w._zs is None
    assert list(out.glob("*.tmp*")) == []
    assert not (out / f"depth{CW.EXT}").exists()
