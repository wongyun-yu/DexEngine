"""Readers for the hard-linked rollouts of one placement cell.

Each process owns at most one full rollout. Keep the per-cell post index separate
so ranking, and checking an extension that loses, need no state-array allocation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def identity(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def post_index(path: Path) -> tuple[dict, list[str], list[int], list[str]]:
    """NpzFile inflates the entire member for every subscript. Read it once before indexing."""
    with np.load(path, allow_pickle=False) as z:
        names = [str(x) for x in z["clip_names"]]
        kept = [names[int(i)] for i in z["kept_clip"]]
        return json.loads(str(z["meta"])), kept, [int(r) for r in z["kept_rank"]], names


class LastRollout:
    """One-entry process-local cache. Release the last bundle before opening the next one."""

    def __init__(self, read):
        self._read = read
        self._key = self._value = None

    def __call__(self, path: Path) -> dict:
        key = identity(path)
        if key != self._key:
            self._key = self._value = None
            with np.load(path, allow_pickle=False) as archive:
                self._value = self._read(archive)
            self._key = key
        return self._value


def for_post(z) -> dict:
    """Keep the native state dtype. The collision check converts only its selected slice."""
    return {
        "entities": json.loads(str(z["entities"])),
        "clip_names": [str(x) for x in z["clip_names"]],
        "kept_clip": np.asarray(z["kept_clip"], np.int64),
        "kept_offset": np.asarray(z["kept_offset"], np.int64),
        "kept_length": np.asarray(z["kept_length"], np.int64),
        "kept_rank": np.asarray(z["kept_rank"], np.int64),
        "states": z["states"],
    }


def all_arrays(z) -> dict:
    return {name: z[name] for name in z.files}
