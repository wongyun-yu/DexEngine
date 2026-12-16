"""Seed private Kit caches from a completed render without sharing writable state."""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from pathlib import Path

CACHE_DIRS = ("nv_shadercache", "shadercache", "DerivedDataCache")


def _ignore(directory: str, names: list[str]) -> list[str]:
    return [
        name
        for name in names
        if name.startswith("app_instance_lock") or name.endswith(".lock") or (Path(directory) / name).is_symlink()
    ]


def seed_cache(source: Path, portable: Path) -> int:
    """Copy only missing cache directories. The launcher holds the lane lock during this operation."""
    start = time.monotonic()
    source = source.resolve()
    cache = portable / "cache"
    if any(p.is_symlink() for p in (portable.parent, portable, cache)):
        raise ValueError(f"Kit cache must be private to its lane: {cache}")
    cache = cache.resolve()
    folders = [source / name for name in CACHE_DIRS if (source / name).is_dir() and not (source / name).is_symlink()]
    if not folders:
        raise ValueError(f"Kit cache seed has no shader or derived data directories: {source}")
    if cache.is_relative_to(source) or source.is_relative_to(cache):
        raise ValueError(f"Kit cache seed and lane cache overlap: {source}, {cache}")
    cache.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in folders:
        dst = cache / src.name
        if dst.is_symlink():
            raise ValueError(f"Kit cache must be private to its lane: {dst}")
        if dst.is_dir():
            continue
        with tempfile.TemporaryDirectory(prefix=".seed-", dir=cache) as tmp:
            built = Path(tmp) / src.name
            shutil.copytree(src, built, ignore=_ignore)
            os.rename(built, dst)
        copied += 1
    print(f"[KIT_CACHE] copied={copied} seconds={time.monotonic() - start:.3f} cache={cache}", flush=True)
    return copied
