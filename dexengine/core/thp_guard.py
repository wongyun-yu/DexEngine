"""Process-level Transparent Huge Page (THP) compaction storm guard.

On multi-worker Linux hosts with ``/sys/kernel/mm/transparent_hugepage/defrag = madvise``,
NumPy's default ``MADV_HUGEPAGE`` hint on large arrays can trigger kernel direct memory compaction
storms (high ``sy%``, high memory PSI, stalled worker slots) even when hundreds of GiB are free.

Calling :func:`disable_thp_compaction` early (before ``import numpy``):
  1. Exports ``NUMPY_MADVISE_HUGEPAGE=0`` (unless explicitly overridden by the caller) and drops
     ``THP_MEM_ALLOC_ENABLE`` so NumPy/PyTorch do not request THP on large allocations.
  2. Invokes Linux ``prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0)`` (kernel >= 3.15, no privileges needed),
     which is inherited across ``fork``/``exec`` by all child workers (Isaac Sim, render, ffmpeg).

Opt out with ``DEXENGINE_ALLOW_THP=1``.
"""

from __future__ import annotations

import ctypes
import os
import sys

_PR_SET_THP_DISABLE = 41
_PR_GET_THP_DISABLE = 42


def disable_thp_compaction() -> bool:
    """Disable THP allocation hints for this process and all child processes. Returns True if applied."""
    if os.environ.get("DEXENGINE_ALLOW_THP", "").strip().lower() in ("1", "true", "yes"):
        return False
    os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    os.environ.pop("THP_MEM_ALLOC_ENABLE", None)
    if not sys.platform.startswith("linux"):
        return True
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        rc = int(libc.prctl(_PR_SET_THP_DISABLE, 1, 0, 0, 0))
        return rc == 0
    except Exception:  # noqa: BLE001 — non-glibc or sandboxed libc: env var still protects NumPy
        return False


def thp_disabled() -> bool | None:
    """Query Linux ``PR_GET_THP_DISABLE`` for the current process (None on non-Linux)."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        val = int(libc.prctl(_PR_GET_THP_DISABLE, 0, 0, 0, 0))
        return bool(val == 1)
    except Exception:  # noqa: BLE001
        return None
