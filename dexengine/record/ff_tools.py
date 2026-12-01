"""The record's ffmpeg / ffprobe executables: one rule for the store's writers and checkers (store.lerobot and its
callers: store.store, text.sources).

  rule     PATH, else ~/.local/bin (a host without a system ffmpeg keeps a static build there).
           Missing is an error (InputMissingError) — never a silent path guess.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from dexengine.core.errors import InputMissingError

TOOLS_MARK = "[COLLECT_TOOLS]"


def find(name: str) -> str | None:
    """`name` on PATH, else in ~/.local/bin, else None."""
    return shutil.which(name) or shutil.which(name, path=str(Path.home() / ".local" / "bin"))


def need(name: str, why: str) -> str:
    """`name` by the rule (module doc); missing raises, naming `why` it is needed."""
    b = find(name)
    if not b:
        raise InputMissingError(f"{TOOLS_MARK} {name} not found on PATH or in ~/.local/bin ({why})")
    return b
