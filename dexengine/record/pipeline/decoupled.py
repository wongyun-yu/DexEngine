"""CPU/GPU decoupled two-stage bundle queue for mass-scale Stage-4 generation (v0.5.5).

In monolithic worker loops, GPU pods spend ~39% of wall time at 0-5% GPU utilization running CPU-only STEP_B
(cells/statements) and STEP_C (place_gen/bake). Decoupling into two atomic filesystem-backed stages keeps GPU workers
saturated on stage1 record -> augment.session -> render_clip while CPU workers pre-bake ahead:

  pending/ -> [CPU worker: cells + place_gen + bake] -> gpu_ready/ -> [GPU worker: rollout + render] -> done/

All claims use O_CREAT | O_EXCL atomic lock files (safe on shared POSIX/NFS/PVC filesystems) with lease-heartbeat
recovery for crashed workers.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path

STAGES = ("pending", "cpu_claimed", "gpu_ready", "gpu_claimed", "done", "failed")


def gpu_env_defaults() -> dict[str, str]:
    """Recommended mass-scale GPU worker environment (pure-lossless v0.5.5 inference + VRAM + render turbo)."""
    return {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "DEXENGINE_TOKEN_FROZEN_BF16": "1",
        "V05_ACTIVE_ENV_POLICY": "1",
        "V05_COMPACT_WARMUP_BUF": "1",
        "V05_TILED_CAMERA": "1",
        "V05_FAST_OCC": "1",
        "V05_FAST_OVERLAP": "1",
        "V05_FAST_SWEPT": "1",
        "V05_BATCH_REDRAW": "1",
        "V05_FIRST_WARMUP": "8",
    }


def _atomic_write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    os.replace(tmp, path)


def _try_create_exclusive(path: Path, payload: str) -> bool:
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    try:
        os.write(fd, payload.encode("utf-8"))
    finally:
        os.close(fd)
    return True


class StageQueue:
    """Atomic two-stage filesystem queue decoupling CPU prep (STEP_B/bake) from GPU execution (rollout/render)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        for name in STAGES:
            (self.root / name).mkdir(parents=True, exist_ok=True)

    def _p(self, stage: str, bundle_id: str) -> Path:
        return self.root / stage / f"{bundle_id}.json"

    def enqueue(self, bundle_id: str, spec: dict, *, stage: str = "pending") -> bool:
        """Insert a bundle if not already present in any queue stage; returns True if newly enqueued."""
        if any(self._p(s, bundle_id).exists() for s in STAGES):
            return False
        body = dict(spec, bundle_id=bundle_id, enqueued_at=time.time())
        return _try_create_exclusive(self._p(stage, bundle_id), json.dumps(body, indent=1, ensure_ascii=False))

    def _claim(self, src_stage: str, dst_stage: str, worker_id: str) -> dict | None:
        for f in sorted((self.root / src_stage).glob("*.json")):
            bid = f.stem
            dst = self._p(dst_stage, bid)
            claim_doc = {"bundle_id": bid, "worker": worker_id, "claimed_at": time.time(), "heartbeat": time.time()}
            if not _try_create_exclusive(dst, json.dumps(claim_doc, indent=1, ensure_ascii=False)):
                continue
            try:
                spec = json.loads(f.read_text())
            except FileNotFoundError:
                dst.unlink(missing_ok=True)
                continue
            f.unlink(missing_ok=True)
            merged = dict(spec, **claim_doc)
            _atomic_write_json(dst, merged)
            return merged
        return None

    def claim_cpu(self, worker_id: str | None = None) -> dict | None:
        return self._claim("pending", "cpu_claimed", worker_id or f"cpu@{socket.gethostname()}:{os.getpid()}")

    def claim_gpu(self, worker_id: str | None = None) -> dict | None:
        return self._claim("gpu_ready", "gpu_claimed", worker_id or f"gpu@{socket.gethostname()}:{os.getpid()}")

    def heartbeat(self, stage: str, bundle_id: str) -> None:
        p = self._p(stage, bundle_id)
        if p.is_file():
            doc = json.loads(p.read_text())
            doc["heartbeat"] = time.time()
            _atomic_write_json(p, doc)

    def complete_cpu(self, bundle_id: str, prep_meta: dict | None = None) -> None:
        """Promote a finished CPU-prep bundle atomically from cpu_claimed -> gpu_ready."""
        src = self._p("cpu_claimed", bundle_id)
        doc = json.loads(src.read_text())
        doc.update(cpu_done_at=time.time(), prep=dict(prep_meta or {}))
        _atomic_write_json(self._p("gpu_ready", bundle_id), doc)
        src.unlink(missing_ok=True)

    def complete_gpu(self, bundle_id: str, result_meta: dict | None = None) -> None:
        """Promote a finished GPU bundle atomically from gpu_claimed -> done."""
        src = self._p("gpu_claimed", bundle_id)
        doc = json.loads(src.read_text())
        doc.update(done_at=time.time(), result=dict(result_meta or {}))
        _atomic_write_json(self._p("done", bundle_id), doc)
        src.unlink(missing_ok=True)

    def fail(self, stage: str, bundle_id: str, error: str) -> None:
        src = self._p(stage, bundle_id)
        doc = json.loads(src.read_text()) if src.is_file() else {"bundle_id": bundle_id}
        doc.update(failed_stage=stage, failed_at=time.time(), error=str(error))
        _atomic_write_json(self._p("failed", bundle_id), doc)
        src.unlink(missing_ok=True)

    def reclaim_stale(self, lease_s: float = 3600.0, now: float | None = None) -> dict[str, list[str]]:
        """Requeue stale claims whose heartbeat is older than lease_s back to their ready stage."""
        t = time.time() if now is None else float(now)
        reclaimed: dict[str, list[str]] = {"cpu": [], "gpu": []}
        for key, src_s, dst_s in (("cpu", "cpu_claimed", "pending"), ("gpu", "gpu_claimed", "gpu_ready")):
            for f in sorted((self.root / src_s).glob("*.json")):
                try:
                    doc = json.loads(f.read_text())
                except (FileNotFoundError, ValueError):
                    continue
                hb = float(doc.get("heartbeat", doc.get("claimed_at", 0.0)))
                if t - hb > lease_s:
                    doc["reclaimed_at"] = t
                    _atomic_write_json(self._p(dst_s, f.stem), doc)
                    f.unlink(missing_ok=True)
                    reclaimed[key].append(f.stem)
        return reclaimed

    def counts(self) -> dict[str, int]:
        return {s: sum(1 for _ in (self.root / s).glob("*.json")) for s in STAGES}


def run_cpu_worker(q: StageQueue, prep_fn, *, worker_id: str | None = None, max_items: int = 0) -> int:
    """Drain pending bundles through prep_fn(item) -> prep_meta and hand off to gpu_ready."""
    done = 0
    while not max_items or done < max_items:
        item = q.claim_cpu(worker_id)
        if item is None:
            break
        bid = item["bundle_id"]
        try:
            q.complete_cpu(bid, prep_fn(item) or {})
            done += 1
        except Exception as exc:  # noqa: BLE001 — worker logs failure and keeps draining
            q.fail("cpu_claimed", bid, f"{type(exc).__name__}: {exc}")
    return done


def run_gpu_worker(q: StageQueue, gpu_fn, *, worker_id: str | None = None, max_items: int = 0) -> int:
    """Drain gpu_ready bundles through gpu_fn(item) -> result_meta (0 CPU-only stalls)."""
    done = 0
    while not max_items or done < max_items:
        item = q.claim_gpu(worker_id)
        if item is None:
            break
        bid = item["bundle_id"]
        try:
            q.complete_gpu(bid, gpu_fn(item) or {})
            done += 1
        except Exception as exc:  # noqa: BLE001 — worker logs failure and keeps draining
            q.fail("gpu_claimed", bid, f"{type(exc).__name__}: {exc}")
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="Shared StageQueue directory")
    ap.add_argument("--role", choices=("status", "reclaim", "env"), default="status")
    ap.add_argument("--lease-s", type=float, default=3600.0)
    args = ap.parse_args()
    if args.role == "env":
        print(json.dumps(gpu_env_defaults(), indent=2))
        return
    q = StageQueue(Path(args.root))
    if args.role == "reclaim":
        print(json.dumps({"reclaimed": q.reclaim_stale(args.lease_s), "counts": q.counts()}, indent=2))
    else:
        print(json.dumps(q.counts(), indent=2))


if __name__ == "__main__":
    main()
