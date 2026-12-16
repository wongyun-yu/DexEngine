"""Place lossless depth files in a dataset chunk without reading every compressed frame.

File size selects candidates. Hash only collisions, and revalidate the file behind every cached
match before linking it. A redraw may have replaced a previously indexed episode.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dexengine.core.atomic import link_or_copy
from dexengine.core.hashing import sha256_file
from dexengine.record.render.depth import EXT


def _unchanged(a: os.stat_result, b: os.stat_result) -> bool:
    return (
        os.path.samestat(a, b)
        and a.st_size == b.st_size
        and a.st_mtime_ns == b.st_mtime_ns
        and a.st_ctime_ns == b.st_ctime_ns
    )


@dataclass
class _Bucket:
    pending: dict[Path, None] = field(default_factory=dict)
    known: dict[str, dict[Path, os.stat_result]] = field(default_factory=dict)

    def remember(self, dst: Path, key: str | None, expected: os.stat_result, sibling: Path | None = None):
        # Another producer can replace dst between publication and stat. Never assign its bytes our digest.
        if key is not None:
            actual = dst.stat()
            if os.path.samestat(expected, actual) and expected.st_mtime_ns == actual.st_mtime_ns:
                self.known[key][dst] = actual
                if sibling is not None:
                    self.known[key][sibling] = actual
                return
        self.pending[dst] = None

    def find(self, src: Path, dst: Path, source: os.stat_result):
        """Return a verified sibling and the source digest, if a comparison was necessary."""
        if not self.known and (not self.pending or (len(self.pending) == 1 and dst in self.pending)):
            return None, None
        key = sha256_file(src)
        matches = self.known.setdefault(key, {})
        for path in tuple(matches):
            if path == dst:
                continue
            try:
                info = path.stat()
            except FileNotFoundError:
                del matches[path]
                continue
            if _unchanged(info, matches[path]):
                return (path, info), key
            del matches[path]
            self.pending[path] = None
        while self.pending:
            path, _ = self.pending.popitem()
            if path == dst:
                continue
            try:
                info = path.stat()
                if info.st_size != source.st_size:
                    continue
                digest = key if os.path.samestat(info, source) else sha256_file(path)
                if not _unchanged(info, path.stat()):
                    continue
            except FileNotFoundError:
                continue
            self.known.setdefault(digest, {})[path] = info
            if digest == key:
                return (path, info), key
        return None, key


@lru_cache(maxsize=32)
def _chunk(directory: Path, device: int, inode: int) -> dict[int, _Bucket]:
    """Use a fresh index if a new run recreated the same directory."""
    chunks: dict[int, _Bucket] = {}
    for path in sorted(directory.glob(f"*{EXT}"), reverse=True):
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            continue
        chunks.setdefault(size, _Bucket()).pending[path] = None
    return chunks


_LOCKS = tuple(threading.Lock() for _ in range(32))


def place(src: Path, dst: Path) -> str | None:
    """Link a byte-identical sibling if available, otherwise publish the source."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    directory = dst.parent.resolve()
    dst = directory / dst.name
    with _LOCKS[hash(directory) % len(_LOCKS)]:
        parent = directory.stat()
        source = src.stat()
        index = _chunk(directory, parent.st_dev, parent.st_ino)
        bucket = index.setdefault(source.st_size, _Bucket())
        hit, key = bucket.find(src, dst, source)
        if hit:
            sibling, info = hit
            try:
                link_or_copy(sibling, dst, expected=info)
            except FileNotFoundError:
                # Another writer replaced the sibling. Use the real source for this episode.
                bucket.known[key].pop(sibling, None)
            else:
                bucket.remember(dst, key, info, sibling)
                return sibling.name
        link_or_copy(src, dst)
        bucket.remember(dst, key, source)
        return None
