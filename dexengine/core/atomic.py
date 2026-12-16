"""Publish files in one rename. Callers own the directory and any read-modify-write lock."""

from __future__ import annotations

import errno
import os
import shutil
from pathlib import Path


def write_atomic(p: Path, text: str, *, encoding: str | None = None) -> None:
    """Keep the prior file intact on error. Each writer owns only its own same-directory temporary file."""
    tmp = p.with_name(f".write-{os.urandom(12).hex()}.tmp")
    stream = tmp.open("x", encoding=encoding)
    try:
        with stream:
            stream.write(text)
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def link_or_copy(src: Path, dst: Path, *, expected: os.stat_result | None = None) -> None:
    """Publish a hard link or a cross-filesystem copy. Keep any prior output intact until success.

    For a deduplication hit, check the linked inode before publishing. A concurrent redraw can
    replace a sibling between lookup and link. Creating a link itself changes ctime.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".link-{os.urandom(12).hex()}.tmp")
    try:
        os.link(src, tmp)
    except OSError as exc:
        if expected is not None or exc.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP, errno.EMLINK):
            raise
        # The source is a complete, immutable file from another mount.
        try:
            shutil.copy2(src, tmp)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        if expected is not None:
            current = tmp.stat()
            if not os.path.samestat(current, expected) or current.st_mtime_ns != expected.st_mtime_ns:
                raise FileNotFoundError(f"linked source changed during publication: {src}")
        os.replace(tmp, dst)
    finally:
        # rename is a no-op when both names already point to the same inode.
        tmp.unlink(missing_ok=True)
