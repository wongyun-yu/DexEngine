"""CPU scan for Stage 4 slot statements. All trees participate, in stable key order."""

from __future__ import annotations

import json
import multiprocessing as mp
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dexengine.core import capacity
from dexengine.core.errors import input_missing

STEP = "dexengine.record.store.slot_scan"
# Importing geometry libraries in fresh processes costs more than a small bundle scan.
MIN_PARALLEL_TREES = 32


def _measure(job: tuple[str, Path, bool]) -> tuple[str, int, int]:
    from dexengine.data.objects import extra_slots as XS
    from dexengine.record.store.slots import artic_joints, die

    key, tree, with_joints = job
    ti = json.loads((tree / "task_info.json").read_text())
    try:
        # Only the class and slot order affect K. Keep the normal routing and K_MAX checks.
        classified = XS.clip_rows(str(tree), ti, strict=False, kinds_only=True)
        rows, _ = XS.slot_rows_of(str(tree), classified)
    except Exception as e:  # noqa: BLE001 — a missing count invalidates the whole statement
        die(input_missing(f"cannot count K — {key}: {type(e).__name__}: {e}"))
    return key, len(rows), artic_joints(ti, key) if with_joints else 0


def measure(roots: list[tuple[str, Path]], *, with_joints: bool) -> Iterator[tuple[str, int, int]]:
    """Read-only workers. Only the caller holding the scan lock publishes the complete result."""
    jobs = [
        (f"{emb}/{tree.name}", tree, with_joints)
        for emb, root in roots
        for tree in sorted(root.iterdir())
        if (tree / "task_info.json").is_file()
    ]
    if len(jobs) < MIN_PARALLEL_TREES or mp.current_process().daemon:
        yield from map(_measure, jobs)
        return
    with capacity.sized(STEP, len(jobs)) as cap:
        if cap.workers == 1:
            yield from map(_measure, jobs)
            return
        # Never inherit a live Kit runtime, a CUDA context or the parent's flock.
        with ProcessPoolExecutor(
            cap.workers, mp_context=mp.get_context("spawn"), initializer=capacity.worker_init, initargs=cap.initargs
        ) as pool:
            for i, result in enumerate(pool.map(_measure, jobs, chunksize=4), 1):
                if i % 128 == 0:
                    print(f"[STMT_CACHE] scanned {i}/{len(jobs)}", flush=True)
                yield result
