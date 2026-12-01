"""record.ff_tools: one ffmpeg / ffprobe rule (PATH, else ~/.local/bin) for the store. A host without a system ffmpeg
(35) keeps a static build in ~/.local/bin; a fixed path there killed every replay render (0 videos)."""

from __future__ import annotations

import stat

import pytest

from dexengine.core.errors import InputMissingError
from dexengine.record import ff_tools as FT
from dexengine.record.store import lerobot as LR


def _home_bin(tmp_path, monkeypatch, names=("ffmpeg", "ffprobe")):
    """A HOME whose ~/.local/bin holds stand-in tools (each writes its own path into its last argument and drains
    stdin), and a PATH without them."""
    b = tmp_path / "home" / ".local" / "bin"
    b.mkdir(parents=True)
    for n in names:
        f = b / n
        f.write_text('#!/bin/sh\nfor a; do out=$a; done\necho "$0" > "$out"\n/bin/cat > /dev/null\n')
        f.chmod(f.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    return b


def test_the_rule_finds_the_home_build_and_the_store_uses_it(tmp_path, monkeypatch):
    b = _home_bin(tmp_path, monkeypatch)
    assert FT.find("ffmpeg") == str(b / "ffmpeg") == LR.ffmpeg_bin()
    assert LR.ffprobe_bin() == str(b / "ffprobe")


def test_a_missing_tool_raises(tmp_path, monkeypatch):
    _home_bin(tmp_path, monkeypatch, names=("ffmpeg",))
    with pytest.raises(InputMissingError, match=r"\[COLLECT_TOOLS\].* ffprobe not found on PATH or in ~/.local/bin"):
        LR.ffprobe_bin()
