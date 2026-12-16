"""Ready files, claims and durable handoffs for the two-stage collection pipeline.

The worker holds a single claim at a time. CPU completion publishes a GPU-ready manifest, and GPU
completion publishes the result. Recovery can discard a stale claim when a later state already exists.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from dexengine.record.pipeline import claims

STAGES = ("pending", "cpu_claimed", "gpu_ready", "gpu_claimed", "done", "failed")
DEFAULT_LEASE_TTL_S = claims.DEFAULT_CLAIM_TTL_S
DEFAULT_MAX_FAILURES = 3


def bundle_group_key(spec: dict) -> tuple[str, str]:
    """Grouping key `(hand, app_key|scene|dataset)` so persistent Kit workers run matching bundles back-to-back."""
    hand = str(spec.get("hand") or "")
    scene = str(spec.get("app_key") or spec.get("scene") or spec.get("dataset") or "")
    return (hand, scene)


class StageQueue:
    """Atomic two-stage filesystem queue decoupling CPU prep (STEP_B/bake/stats) from GPU execution (rollout/render).

    ClaimLease provides atomic claims, live heartbeats and stale claim recovery. A worker releases its
    claim after publishing the next state. GPU workers prefer matching hand and session keys.
    """

    def __init__(
        self,
        root: Path,
        *,
        lease_ttl_s: float = DEFAULT_LEASE_TTL_S,
        max_failures: int = DEFAULT_MAX_FAILURES,
    ):
        self.root = Path(root)
        self.lease_ttl_s = max(1.0, float(lease_ttl_s))
        self.max_failures = max(1, int(max_failures))
        for name in STAGES:
            (self.root / name).mkdir(parents=True, exist_ok=True)

    def _p(self, stage: str, bundle_id: str) -> Path:
        return self.root / stage / f"{bundle_id}.json"

    def get_lease(self, stage: str, bundle_id: str) -> claims.ClaimLease:
        """Return a `ClaimLease` handle bound to an active stage claim."""
        return claims.ClaimLease.from_path(self._p(stage, bundle_id), max_failures=self.max_failures)

    def enqueue(self, bundle_id: str, spec: dict, *, stage: str = "pending") -> bool:
        """Insert a bundle if not already present in any queue stage; returns True if newly enqueued."""
        if any(self._p(s, bundle_id).exists() for s in STAGES):
            return False
        body = dict(spec, bundle_id=bundle_id, enqueued_at=time.time())
        return claims.create_exclusive_json(self._p(stage, bundle_id), body)

    def enqueue_many(self, specs: list[dict], *, stage: str = "pending") -> dict[str, int]:
        """Bulk enqueue specs (each must carry 'bundle_id'); skips duplicates already in any stage."""
        added = 0
        skipped = 0
        for sp in specs:
            bid = str(sp["bundle_id"])
            if self.enqueue(bid, sp, stage=stage):
                added += 1
            else:
                skipped += 1
        return {"added": added, "skipped": skipped}

    @staticmethod
    def _candidate(path: Path):
        try:
            info = path.stat()
            return json.loads(path.read_text(encoding="utf-8")), info
        except FileNotFoundError:
            return None  # Another worker already claimed it.

    def _try_claim(self, f: Path, candidate, dst_stage: str, worker_id: str, ttl_s: float) -> dict | None:
        """Publish the lease, then retire the exact ready file that was read. A lost race has no side effects."""
        spec, info = candidate
        bid = f.stem
        now = time.time()
        # Install the complete, recoverable claim *before* removing its ready file.
        # A crash between the two operations can then be reconciled without losing the payload.
        payload = dict(spec, worker=worker_id, claimed_at=now, heartbeat=now, attempts=int(spec.get("attempts", 0)) + 1)
        lease = claims.ClaimLease.acquire(
            self.root / dst_stage,
            bid,
            owner=worker_id,
            stage=dst_stage,
            ttl_s=ttl_s,
            max_failures=self.max_failures,
            extra=payload,
            now=now,
            handle_signals=False,
        )
        if lease is None:
            return None
        try:
            # Another worker may have claimed, failed and requeued the same name while
            # we waited. Do not consume the new manifest with the old attempt counter.
            current = f.stat()
            if not os.path.samestat(info, current) or info.st_mtime_ns != current.st_mtime_ns:
                lease.release()
                return None
            f.unlink()
        except FileNotFoundError:
            lease.release()
            return None
        except OSError:
            lease.release()
            raise
        return lease.meta

    def _claims(
        self,
        dst_stage: str,
        worker_id: str | None,
        preferred_group: tuple[str, str] | None = None,
        ttl_s: float | None = None,
    ) -> Iterator[dict]:
        """A private iterator per worker. Only the current item has an active claim."""
        src_stage = "pending" if dst_stage == "cpu_claimed" else "gpu_ready"
        worker_id = worker_id or f"{dst_stage.split('_')[0]}@{socket.gethostname()}:{os.getpid()}"
        eff_ttl = self.lease_ttl_s if ttl_s is None else max(1.0, float(ttl_s))
        deferred: dict[tuple[str, str], list[Path]] = {}
        for path in sorted((self.root / src_stage).glob("*.json")):
            if path.name.startswith(".") or not (candidate := self._candidate(path)):
                continue
            if src_stage == "gpu_ready" and preferred_group is not None:
                key = bundle_group_key(candidate[0])
                if key != preferred_group:
                    deferred.setdefault(key, []).append(path)
                    continue
            item = self._try_claim(path, candidate, dst_stage, worker_id, eff_ttl)
            if item is not None:
                # Two lanes can read the same plan. Only its owner will actually have that Kit loaded.
                if src_stage == "gpu_ready" and preferred_group is None:
                    preferred_group = bundle_group_key(item)
                yield item
        # Keep only paths for deferred groups. Re-read the current manifest before claiming.
        for group in deferred.values():
            for path in group:
                if candidate := self._candidate(path):
                    item = self._try_claim(path, candidate, dst_stage, worker_id, eff_ttl)
                    if item is not None:
                        yield item

    def claim_cpu(self, worker_id: str | None = None, *, ttl_s: float | None = None) -> dict | None:
        return next(self._claims("cpu_claimed", worker_id, ttl_s=ttl_s), None)

    def claim_gpu(
        self,
        worker_id: str | None = None,
        *,
        preferred_group: tuple[str, str] | None = None,
        ttl_s: float | None = None,
    ) -> dict | None:
        return next(self._claims("gpu_claimed", worker_id, preferred_group, ttl_s), None)

    def worker_claims(self, stage: str, worker_id: str | None) -> Iterator[dict | None]:
        """Rescan after each pass for concurrent arrivals and retries. Only an empty pass reports idle."""
        if stage not in ("cpu_claimed", "gpu_claimed"):
            raise ValueError(f"unknown claim stage {stage}")
        preferred = None
        while True:
            busy = False
            for item in self._claims(stage, worker_id, preferred):
                busy = True
                if stage == "gpu_claimed":
                    preferred = bundle_group_key(item)
                yield item
            if not busy:
                yield None

    def heartbeat(self, stage: str, bundle_id: str, *, now: float | None = None) -> None:
        p = self._p(stage, bundle_id)
        if p.is_file():
            claims.ClaimLease.from_path(p, max_failures=self.max_failures).heartbeat(now=now)

    def _promote(self, bundle_id: str, source: str, target: str, **updates) -> None:
        lease = self.get_lease(source, bundle_id)
        doc = lease.read()
        if doc is None:
            raise FileNotFoundError(f"{source} lease missing for {bundle_id}")
        doc.update(updates)
        claims.write_json_atomic(self._p(target, bundle_id), doc)
        lease.commit()

    def complete_cpu(self, bundle_id: str, prep_meta: dict | None = None) -> None:
        self._promote(
            bundle_id, "cpu_claimed", "gpu_ready", cpu_done_at=time.time(), prep=dict(prep_meta or {}), fail_count=0
        )

    def complete_gpu(self, bundle_id: str, result_meta: dict | None = None) -> None:
        self._promote(bundle_id, "gpu_claimed", "done", done_at=time.time(), result=dict(result_meta or {}))

    def fail(self, stage: str, bundle_id: str, error: str) -> dict:
        return self.fail_or_retry(stage, bundle_id, error, max_failures=1)

    def fail_or_retry(self, stage: str, bundle_id: str, error: str, *, max_failures: int | None = None) -> dict:
        """Release claim and requeue back to ready stage until `fail_count >= max_failures`, then move to `failed/`."""
        retry_dst = "gpu_ready" if stage == "gpu_claimed" else "pending"
        lease = self.get_lease(stage, bundle_id)
        cap = self.max_failures if max_failures is None else max(1, int(max_failures))

        def _requeue(doc: dict) -> None:
            doc["requeued_at"] = time.time()
            claims.write_json_atomic(self._p(retry_dst, bundle_id), doc)

        return lease.fail_and_release(
            error,
            max_failures=cap,
            on_retry_requeue=_requeue,
            on_terminal_fail=lambda doc: claims.write_json_atomic(self._p("failed", bundle_id), doc),
        )

    def requeue_failed(self, bundle_id: str | None = None, *, to_stage: str = "pending") -> list[str]:
        """Move one or all failed items back to `to_stage` (default 'pending', or 'gpu_ready' if CPU prep finished)."""
        if to_stage not in ("pending", "gpu_ready"):
            raise ValueError(f"to_stage must be 'pending' or 'gpu_ready', got {to_stage!r}")
        moved: list[str] = []
        files = [self._p("failed", bundle_id)] if bundle_id else sorted((self.root / "failed").glob("*.json"))
        for f in files:
            if not f.is_file():
                continue
            doc = json.loads(f.read_text(encoding="utf-8"))
            doc.pop("failed_stage", None)
            doc.pop("failed_at", None)
            doc.pop("error", None)
            doc.pop("last_error", None)
            doc.pop("terminal", None)
            doc["fail_count"] = 0
            doc["requeued_at"] = time.time()
            claims.write_json_atomic(self._p(to_stage, f.stem), doc)
            f.unlink(missing_ok=True)
            moved.append(f.stem)
        return moved

    def reclaim_stale(
        self,
        lease_s: float = DEFAULT_LEASE_TTL_S,
        now: float | None = None,
        *,
        host: str | None = None,
        pid_alive=claims.is_pid_alive,
    ) -> dict[str, list[str]]:
        """Requeue stale claims (heartbeat > lease_s OR dead same-host PID) back to their ready stage."""
        t = time.time() if now is None else float(now)
        reclaimed: dict[str, list[str]] = {"cpu": [], "gpu": []}
        for key, src_s, dst_s in (("cpu", "cpu_claimed", "pending"), ("gpu", "gpu_claimed", "gpu_ready")):

            def _requeue(doc: dict, reason: str, _dst: str = dst_s) -> None:
                bid = str(doc["bundle_id"])
                # A worker can disappear after publishing the next stage but before releasing the old lease.
                # Never replay an already promoted item, or overwrite a retry with its older claim.
                later = ("gpu_ready", "gpu_claimed") if _dst == "pending" else ()
                if any(self._p(s, bid).exists() for s in (*later, "done", "failed")):
                    return
                out = dict(doc, reclaimed_at=t, reclaim_reason=reason)
                claims.create_exclusive_json(self._p(_dst, bid), out)

            recs = claims.reconcile_stale_claims(
                self.root / src_s,
                ttl_s=lease_s,
                now=t,
                host=host,
                pid_alive=pid_alive,
                on_reclaim=_requeue,
            )
            reclaimed[key] = [r["bundle_id"] for r in recs]
        return reclaimed

    def counts(self) -> dict[str, int]:
        return {s: sum(1 for _ in (self.root / s).glob("*.json")) for s in STAGES}


class LeaseHeartbeat:
    """Background daemon thread that renews a StageQueue lease while a long CPU/GPU step runs."""

    def __init__(self, q: StageQueue, stage: str, bundle_id: str, interval_s: float = 60.0):
        self.q, self.stage, self.bundle_id = q, stage, bundle_id
        self.interval_s = max(0.05, float(interval_s))
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, name=f"s4_hb_{stage}:{bundle_id}", daemon=True)
        self.beats = 0

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.q.heartbeat(self.stage, self.bundle_id)
                self.beats += 1
            except OSError:
                pass

    def __enter__(self) -> LeaseHeartbeat:
        self._th.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._th.join(timeout=2.0)
