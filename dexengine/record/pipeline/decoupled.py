"""CPU/GPU decoupled two-stage bundle queue & worker runner for mass-scale Stage-4 generation (v0.6).

In monolithic worker loops, GPU pods spend ~35-45% of wall time at 0-5% GPU utilization running CPU-only STEP_B
(f0_prejudge / cells / statements) and STEP_C CPU prep (place_gen / bake). Decoupling into two atomic
filesystem-backed stages keeps GPU workers saturated on Stage-1 record -> augment.session -> K=4 batched render_clip
while CPU workers pre-bake ahead:

  pending/ -> [CPU worker: f0_prejudge + cells + place_gen + bake] -> gpu_ready/
           -> [GPU worker: K=4 batched rollout + render_clip (NVENC + zstd-6)] -> done/

All claims use O_CREAT | O_EXCL atomic lock files (safe on shared POSIX/NFS/PVC filesystems) with automatic
background LeaseHeartbeat renewal and crash/eviction lease reclamation.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from dexengine.record.pipeline import gate as GATE
from dexengine.record.pipeline import watchdog as WD

STAGES = ("pending", "cpu_claimed", "gpu_ready", "gpu_claimed", "done", "failed")
#: CPU-only stages routed to CPU workers so GPU workers stay saturated back-to-back on rollout + render.
CPU_ONLY_STAGES = ("f0_prejudge", "cells", "place_gen", "bake", "lerobot:stats")
DEFAULT_LEASE_TTL_S = GATE.DEFAULT_CLAIM_TTL_S
DEFAULT_MAX_FAILURES = 3


def bundle_group_key(spec: dict) -> tuple[str, str]:
    """Grouping key `(hand, app_key|scene|dataset)` so persistent Kit workers run matching bundles back-to-back."""
    hand = str(spec.get("hand") or "")
    scene = str(spec.get("app_key") or spec.get("scene") or spec.get("dataset") or "")
    return (hand, scene)


def cpu_env_defaults(*, bake_variant_s: int = 1800, omp_threads: int = 2) -> dict[str, str]:
    """Recommended v0.6 CPU worker env (bounded BLAS/torch threads + resilient bake variant timeout)."""
    t = str(max(1, int(omp_threads)))
    return {
        "DEXENGINE_BAKE_VARIANT_S": str(max(300, int(bake_variant_s))),
        "OMP_NUM_THREADS": t,
        "MKL_NUM_THREADS": t,
        "OPENBLAS_NUM_THREADS": t,
        "TORCH_NUM_THREADS": t,
    }


def gpu_env_defaults(
    *,
    batch_envs: int | str = 4,
    nvenc: bool | str = True,
    zstd_level: int = 6,
    persist_stall_s: int = 360,
    beautify: bool = True,
) -> dict[str, str]:
    """Recommended v0.6 GPU worker env (batched TiledCamera + NVENC + zstd-6 + Balanced Beautify)."""
    if isinstance(batch_envs, str) and batch_envs.strip().lower() == "auto":
        k_val = "auto"
    else:
        k_val = str(max(1, int(batch_envs)))
    if isinstance(nvenc, str) and nvenc.strip().lower() == "auto":
        nv_val = "auto"
    else:
        nv_val = "1" if nvenc else "0"
    z = max(1, min(19, int(zstd_level)))
    st = max(30, int(persist_stall_s))
    return {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "DEXENGINE_TOKEN_FROZEN_BF16": "1",
        "V05_ACTIVE_ENV_POLICY": "1",
        "V05_COMPACT_WARMUP_BUF": "1",
        "V05_TILED_CAMERA": "1",
        "V05_BATCH_ENVS": k_val,
        "V05_NVENC": nv_val,
        "V05_DEPTH_ZSTD_LEVEL": str(z),
        "V05_FAST_OCC": "1",
        "V05_FAST_OVERLAP": "1",
        "V05_FAST_SWEPT": "1",
        "V05_BATCH_REDRAW": "1",
        "V05_FIRST_WARMUP": "8",
        "V05_GROUP_ALL_RANDOM": "1",
        "V05_FUSE_CHOOSE_D": "1",
        "V05_PERSIST_STALL_S": str(st),
        "V06_BEAUTIFY": "1" if beautify else "0",
    }


def _atomic_write_json(path: Path, data: dict) -> None:
    GATE._write_json_atomic(path, data)


class StageQueue:
    """Atomic two-stage filesystem queue decoupling CPU prep (STEP_B/bake/stats) from GPU execution (rollout/render).

    Uses `ClaimLease` for atomic POSIX/NFS claim creation, live heartbeat renewal, guaranteed release on terminal
    failure, automatic stale TTL / dead same-host PID reclamation, and sticky `(hand, app_key/scene)` GPU affinity.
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

    def get_lease(self, stage: str, bundle_id: str) -> GATE.ClaimLease:
        """Return a `ClaimLease` handle bound to an active stage claim."""
        return GATE.ClaimLease.from_path(self._p(stage, bundle_id), max_failures=self.max_failures)

    def enqueue(self, bundle_id: str, spec: dict, *, stage: str = "pending") -> bool:
        """Insert a bundle if not already present in any queue stage; returns True if newly enqueued."""
        if any(self._p(s, bundle_id).exists() for s in STAGES):
            return False
        body = dict(spec, bundle_id=bundle_id, enqueued_at=time.time())
        return GATE._create_exclusive_json(self._p(stage, bundle_id), body)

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

    def _ordered_candidates(self, src_stage: str, preferred_group: tuple[str, str] | None = None) -> list[Path]:
        files = [f for f in sorted((self.root / src_stage).glob("*.json")) if not f.name.startswith(".")]
        if preferred_group is None or len(files) <= 1:
            return files
        matching: list[Path] = []
        others: list[Path] = []
        for f in files:
            try:
                spec = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                others.append(f)
                continue
            if bundle_group_key(spec) == preferred_group:
                matching.append(f)
            else:
                others.append(f)
        return matching + others

    def _claim(
        self,
        src_stage: str,
        dst_stage: str,
        worker_id: str,
        *,
        preferred_group: tuple[str, str] | None = None,
        ttl_s: float | None = None,
    ) -> dict | None:
        eff_ttl = self.lease_ttl_s if ttl_s is None else max(1.0, float(ttl_s))
        for f in self._ordered_candidates(src_stage, preferred_group=preferred_group):
            bid = f.stem
            now = time.time()
            lease = GATE.ClaimLease.acquire(
                self.root / dst_stage,
                bid,
                owner=worker_id,
                stage=dst_stage,
                ttl_s=eff_ttl,
                max_failures=self.max_failures,
                extra={"worker": worker_id, "claimed_at": now, "heartbeat": now},
                now=now,
                handle_signals=False,
            )
            if lease is None:
                continue
            try:
                spec = json.loads(f.read_text(encoding="utf-8"))
            except FileNotFoundError:
                lease.release()
                continue
            f.unlink(missing_ok=True)
            merged = dict(spec)
            merged.update(lease.meta)
            merged["worker"] = worker_id
            merged["claimed_at"] = lease.meta["acquired_at"]
            merged["heartbeat"] = lease.meta["heartbeat_at"]
            merged["fail_count"] = int(spec.get("fail_count", 0))
            merged["attempts"] = int(spec.get("attempts", 0)) + 1
            lease.update(merged)
            return merged
        return None

    def claim_cpu(self, worker_id: str | None = None, *, ttl_s: float | None = None) -> dict | None:
        return self._claim(
            "pending",
            "cpu_claimed",
            worker_id or f"cpu@{socket.gethostname()}:{os.getpid()}",
            ttl_s=ttl_s,
        )

    def claim_gpu(
        self,
        worker_id: str | None = None,
        *,
        preferred_group: tuple[str, str] | None = None,
        ttl_s: float | None = None,
    ) -> dict | None:
        return self._claim(
            "gpu_ready",
            "gpu_claimed",
            worker_id or f"gpu@{socket.gethostname()}:{os.getpid()}",
            preferred_group=preferred_group,
            ttl_s=ttl_s,
        )

    def heartbeat(self, stage: str, bundle_id: str, *, now: float | None = None) -> None:
        p = self._p(stage, bundle_id)
        if p.is_file():
            GATE.ClaimLease.from_path(p, max_failures=self.max_failures).heartbeat(now=now)

    def complete_cpu(self, bundle_id: str, prep_meta: dict | None = None) -> None:
        """Promote a finished CPU-prep bundle atomically from cpu_claimed -> gpu_ready."""
        lease = self.get_lease("cpu_claimed", bundle_id)
        doc = lease.read()
        if doc is None:
            raise FileNotFoundError(f"cpu_claimed lease missing for {bundle_id}")
        doc.update(cpu_done_at=time.time(), prep=dict(prep_meta or {}), fail_count=0)
        _atomic_write_json(self._p("gpu_ready", bundle_id), doc)
        lease.commit()

    def complete_gpu(self, bundle_id: str, result_meta: dict | None = None) -> None:
        """Promote a finished GPU bundle atomically from gpu_claimed -> done."""
        lease = self.get_lease("gpu_claimed", bundle_id)
        doc = lease.read()
        if doc is None:
            raise FileNotFoundError(f"gpu_claimed lease missing for {bundle_id}")
        doc.update(done_at=time.time(), result=dict(result_meta or {}))
        _atomic_write_json(self._p("done", bundle_id), doc)
        lease.commit()

    def fail(self, stage: str, bundle_id: str, error: str) -> dict:
        """Record terminal failure into `failed/` and ALWAYS release the stage claim."""
        lease = self.get_lease(stage, bundle_id)
        return lease.fail_and_release(
            error,
            max_failures=1,
            on_terminal_fail=lambda doc: _atomic_write_json(self._p("failed", bundle_id), doc),
        )

    def fail_or_retry(self, stage: str, bundle_id: str, error: str, *, max_failures: int | None = None) -> dict:
        """Release claim and requeue back to ready stage until `fail_count >= max_failures`, then move to `failed/`."""
        retry_dst = "gpu_ready" if stage == "gpu_claimed" else "pending"
        lease = self.get_lease(stage, bundle_id)
        cap = self.max_failures if max_failures is None else max(1, int(max_failures))

        def _requeue(doc: dict) -> None:
            doc["requeued_at"] = time.time()
            _atomic_write_json(self._p(retry_dst, bundle_id), doc)

        return lease.fail_and_release(
            error,
            max_failures=cap,
            on_retry_requeue=_requeue,
            on_terminal_fail=lambda doc: _atomic_write_json(self._p("failed", bundle_id), doc),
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
            _atomic_write_json(self._p(to_stage, f.stem), doc)
            f.unlink(missing_ok=True)
            moved.append(f.stem)
        return moved

    def reclaim_stale(
        self,
        lease_s: float = DEFAULT_LEASE_TTL_S,
        now: float | None = None,
        *,
        host: str | None = None,
        pid_alive=GATE.is_pid_alive,
    ) -> dict[str, list[str]]:
        """Requeue stale claims (heartbeat > lease_s OR dead same-host PID) back to their ready stage."""
        t = time.time() if now is None else float(now)
        done_ids = {f.stem for f in (self.root / "done").glob("*.json")}
        reclaimed: dict[str, list[str]] = {"cpu": [], "gpu": []}
        for key, src_s, dst_s in (("cpu", "cpu_claimed", "pending"), ("gpu", "gpu_claimed", "gpu_ready")):

            def _requeue(doc: dict, reason: str, _dst: str = dst_s) -> None:
                bid = str(doc["bundle_id"])
                out = dict(doc, reclaimed_at=t, reclaim_reason=reason)
                _atomic_write_json(self._p(_dst, bid), out)

            recs = GATE.reconcile_stale_claims(
                self.root / src_s,
                ttl_s=lease_s,
                now=t,
                host=host,
                pid_alive=pid_alive,
                done_ids=done_ids,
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


def _format_cmd(template: str, item: dict) -> list[str]:
    out = template
    for k, v in item.items():
        if isinstance(v, (str, int, float, bool)):
            out = out.replace("{" + k + "}", str(v))
    return shlex.split(out)


def _resolve_watch_dirs(template: str | None, item: dict) -> tuple[Path, ...]:
    if not template:
        out = item.get("out")
        return (Path(str(out)),) if out else ()
    raw = template
    for k, v in item.items():
        if isinstance(v, (str, int, float, bool)):
            raw = raw.replace("{" + k + "}", str(v))
    return tuple(Path(p) for p in raw.split(",") if p.strip())


def make_cmd_executor(
    template: str,
    *,
    extra_env: dict[str, str] | None = None,
    cwd: Path | None = None,
    timeout_s: float | None = None,
    gate: GATE.ResourceGate | None = None,
    gate_stage: str = "worker",
    gpu: int | None = None,
    watchdog_cfg: WD.WatchdogConfig | None = None,
    watch_dir_template: str | None = None,
):
    """Build a callable(item) -> dict running a formatted command with optional ResourceGate & ProgressWatchdog."""

    def _run_proc(cmd: list[str], env: dict[str, str], item: dict) -> dict:
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, start_new_session=True)
        wd_alert: WD.StallAlert | None = None
        if watchdog_cfg is not None:
            import dataclasses

            wdirs = _resolve_watch_dirs(watch_dir_template, item) or watchdog_cfg.watch_dirs
            cfg = dataclasses.replace(
                watchdog_cfg,
                watch_dirs=wdirs,
                gpu=gpu if watchdog_cfg.gpu is None else watchdog_cfg.gpu,
            )
            with WD.ProgressWatchdog(cfg, bundle_id=str(item.get("bundle_id", "job")), proc=proc) as wd:
                try:
                    rc = proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    WD.terminate_process_group(proc, grace_s=cfg.kill_grace_s)
                    raise
                wd_alert = wd.alert
        else:
            try:
                rc = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                WD.terminate_process_group(proc)
                raise
        wall_s = round(time.perf_counter() - t0, 2)
        if wd_alert is not None:
            raise RuntimeError(f"watchdog {wd_alert.kind} ({wall_s}s): {wd_alert.detail}")
        if rc != 0:
            raise RuntimeError(f"command failed rc={rc} ({wall_s}s): {' '.join(cmd[:6])}")
        return {"rc": 0, "wall_s": wall_s, "cmd": cmd}

    def _exec(item: dict) -> dict:
        cmd = _format_cmd(template, item)
        env = dict(os.environ)
        if extra_env:
            env.update(extra_env)
        if gate is None:
            return _run_proc(cmd, env, item)
        with gate.acquire(stage=gate_stage, gpu=gpu):
            return _run_proc(cmd, env, item)

    return _exec


def _run_worker_loop(
    q: StageQueue,
    *,
    stage: str,
    claim_fn,
    work_fn,
    complete_fn,
    worker_id: str | None = None,
    max_items: int = 0,
    heartbeat_s: float = 60.0,
    poll_s: float = 0.0,
    max_idle_s: float = 0.0,
    max_failures: int = DEFAULT_MAX_FAILURES,
    group_affinity: bool = False,
    reclaim_stale_s: float | None = None,
) -> int:
    done = 0
    idle_since: float | None = None
    preferred_group: tuple[str, str] | None = None
    while not max_items or done < max_items:
        item = claim_fn(worker_id, preferred_group=preferred_group) if group_affinity else claim_fn(worker_id)
        if item is None and reclaim_stale_s is not None and reclaim_stale_s > 0:
            reclaimed = q.reclaim_stale(lease_s=reclaim_stale_s)
            if reclaimed["cpu"] or reclaimed["gpu"]:
                item = claim_fn(worker_id, preferred_group=preferred_group) if group_affinity else claim_fn(worker_id)
        if item is None:
            if poll_s <= 0:
                break
            idle_since = idle_since or time.time()
            if max_idle_s > 0 and time.time() - idle_since >= max_idle_s:
                break
            time.sleep(poll_s)
            continue
        idle_since = None
        if group_affinity:
            preferred_group = bundle_group_key(item)
        bid = item["bundle_id"]
        try:
            with LeaseHeartbeat(q, stage, bid, interval_s=heartbeat_s):
                meta = work_fn(item) or {}
            complete_fn(bid, meta)
            done += 1
        except Exception as exc:  # noqa: BLE001 — worker releases/requeues or fails terminally and keeps draining
            q.fail_or_retry(stage, bid, f"{type(exc).__name__}: {exc}", max_failures=max_failures)
        except BaseException as exc:  # noqa: BLE001 — release claim cleanly on SIGINT/SystemExit before propagating
            q.fail_or_retry(stage, bid, f"{type(exc).__name__}: {exc}", max_failures=max_failures)
            raise
    return done


def run_cpu_worker(
    q: StageQueue,
    prep_fn,
    *,
    worker_id: str | None = None,
    max_items: int = 0,
    heartbeat_s: float = 60.0,
    poll_s: float = 0.0,
    max_idle_s: float = 0.0,
    max_failures: int = DEFAULT_MAX_FAILURES,
    reclaim_stale_s: float | None = None,
) -> int:
    """Drain pending bundles through CPU-only prep (f0/cells/place_gen/bake/stats) and hand off to gpu_ready."""
    return _run_worker_loop(
        q,
        stage="cpu_claimed",
        claim_fn=q.claim_cpu,
        work_fn=prep_fn,
        complete_fn=q.complete_cpu,
        worker_id=worker_id,
        max_items=max_items,
        heartbeat_s=heartbeat_s,
        poll_s=poll_s,
        max_idle_s=max_idle_s,
        max_failures=max_failures,
        group_affinity=False,
        reclaim_stale_s=reclaim_stale_s,
    )


def run_gpu_worker(
    q: StageQueue,
    gpu_fn,
    *,
    worker_id: str | None = None,
    max_items: int = 0,
    heartbeat_s: float = 60.0,
    poll_s: float = 0.0,
    max_idle_s: float = 0.0,
    max_failures: int = DEFAULT_MAX_FAILURES,
    reclaim_stale_s: float | None = None,
) -> int:
    """Drain gpu_ready bundles in sticky `(hand, app_key/scene)` affinity order (0 CPU stalls, minimal Kit restarts)."""
    return _run_worker_loop(
        q,
        stage="gpu_claimed",
        claim_fn=q.claim_gpu,
        work_fn=gpu_fn,
        complete_fn=q.complete_gpu,
        worker_id=worker_id,
        max_items=max_items,
        heartbeat_s=heartbeat_s,
        poll_s=poll_s,
        max_idle_s=max_idle_s,
        max_failures=max_failures,
        group_affinity=True,
        reclaim_stale_s=reclaim_stale_s,
    )


def _load_manifest(path: Path) -> list[dict]:
    """Load bundle specs from JSON (list[dict]) or TSV (`bundle_id\\thand\\tdataset\\temb[\\tout]`)."""
    txt = path.read_text().strip()
    if not txt:
        return []
    if path.suffix.lower() == ".json" or txt.startswith("["):
        data = json.loads(txt)
        if not isinstance(data, list):
            raise ValueError("JSON manifest must be a list of bundle spec objects")
        return [dict(x) for x in data]
    specs: list[dict] = []
    for ln in txt.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        cols = s.split("\t")
        sp = {"bundle_id": cols[0]}
        if len(cols) > 1:
            sp["hand"] = cols[1]
        if len(cols) > 2:
            sp["dataset"] = cols[2]
        if len(cols) > 3:
            sp["emb"] = cols[3]
        if len(cols) > 4:
            sp["out"] = cols[4]
        specs.append(sp)
    return specs


def _add_gate_watchdog_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--gate-dir", type=Path, help="Enable flock ResourceGate in this directory (replaces bash gates)")
    ap.add_argument("--need-ram-gb", type=float, default=0.0, help="RAM floor (GiB) reserved per admitted slot")
    ap.add_argument("--ram-margin-gb", type=float, default=5.0, help="Safety margin (GiB) under cgroup memory limit")
    ap.add_argument("--min-host-avail-gb", type=float, default=0.0, help="Host /proc/meminfo MemAvailable floor (GiB)")
    ap.add_argument("--need-vram-mib", type=int, default=0, help="Per-GPU VRAM floor (MiB) reserved for process life")
    ap.add_argument("--cap-vram-mib", type=int, default=0, help="Optional co-tenancy per-GPU VRAM cap (MiB)")
    ap.add_argument("--max-stage-conc", type=int, default=0, help="Max concurrent slots for this worker stage (0=inf)")
    ap.add_argument(
        "--max-gpu-idle-s", type=float, default=0.0, help="Watchdog GPU<5%% stall kill threshold (s, 0=off)"
    )
    ap.add_argument(
        "--max-no-progress-s", type=float, default=0.0, help="Watchdog 0-artifact stall kill threshold (s, 0=off)"
    )
    ap.add_argument("--watch-dir", help="Output dir template for ProgressWatchdog (e.g. '{out}')")
    ap.add_argument("--reclaim-stale", action="store_true", help="For --role watchdog: reclaim stale leases too")


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="Shared StageQueue directory")
    ap.add_argument(
        "--role",
        choices=("status", "reclaim", "watchdog", "env", "enqueue", "requeue-failed", "cpu-worker", "gpu-worker"),
        default="status",
    )
    ap.add_argument("--manifest", type=Path, help="JSON or TSV bundle manifest for --role enqueue")
    ap.add_argument(
        "--stage", choices=("pending", "gpu_ready"), default="pending", help="Target stage for enqueue/requeue"
    )
    ap.add_argument("--cmd", help="Command template for cpu-worker/gpu-worker (supports {bundle_id}, {hand}, ...)")
    ap.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES override for gpu-worker")
    ap.add_argument(
        "--batch-envs",
        default="auto",
        help="V05_BATCH_ENVS K for v0.6 batched rendering ('auto' or integer, default auto)",
    )
    ap.add_argument("--no-nvenc", action="store_true", help="Disable V05_NVENC hardware encoding in gpu-worker env")
    ap.add_argument(
        "--zstd-level", type=int, default=6, help="V05_DEPTH_ZSTD_LEVEL lossless compression level (default 6)"
    )
    ap.add_argument("--worker-id", help="Explicit worker identity")
    ap.add_argument("--max-items", type=int, default=0, help="Stop after N items (0 = drain until idle)")
    ap.add_argument("--poll-s", type=float, default=0.0, help="Seconds between polls when queue is empty (0 = exit)")
    ap.add_argument(
        "--max-idle-s", type=float, default=0.0, help="Exit polling worker after N idle seconds (0 = forever)"
    )
    ap.add_argument("--heartbeat-s", type=float, default=60.0, help="Lease heartbeat interval in seconds")
    ap.add_argument(
        "--lease-s",
        type=float,
        default=DEFAULT_LEASE_TTL_S,
        help="Stale lease TTL in seconds for ClaimLease / reclaim / watchdog (default 300)",
    )
    ap.add_argument(
        "--max-failures",
        type=int,
        default=DEFAULT_MAX_FAILURES,
        help="Max local failures before moving a bundle to failed/ and releasing claim (default 3)",
    )
    ap.add_argument("--bundle-id", help="Single bundle_id for --role requeue-failed")
    _add_gate_watchdog_args(ap)
    return ap


def _make_gate_and_wd(args: argparse.Namespace, stage: str, root: Path):
    gate = None
    if args.gate_dir is not None:
        caps = {stage: args.max_stage_conc} if args.max_stage_conc > 0 else {}
        gate = GATE.ResourceGate(
            GATE.GateConfig(
                lock_dir=args.gate_dir,
                need_ram_gb=args.need_ram_gb,
                ram_margin_gb=args.ram_margin_gb,
                min_host_avail_gb=args.min_host_avail_gb,
                need_vram_mib=args.need_vram_mib,
                cap_vram_mib=args.cap_vram_mib,
                max_concurrent_by_stage=caps,
            )
        )
    wd_cfg = None
    if args.max_gpu_idle_s > 0 or args.max_no_progress_s > 0:
        gpu_i = int(str(args.gpu).split(",")[0]) if args.gpu and str(args.gpu).split(",")[0].isdigit() else None
        wd_cfg = WD.WatchdogConfig(
            gpu=gpu_i,
            max_gpu_idle_s=args.max_gpu_idle_s,
            max_no_progress_s=args.max_no_progress_s,
            alert_dir=root / "alerts",
        )
    return gate, wd_cfg


def _run_worker_role(args: argparse.Namespace, q: StageQueue, env_cfg: dict[str, str]) -> dict:
    if not args.cmd:
        raise SystemExit(f"--cmd is required for --role {args.role}")
    is_gpu = args.role == "gpu-worker"
    stage = "gpu" if is_gpu else "cpu"
    gate, wd_cfg = _make_gate_and_wd(args, stage, q.root)
    extra_env = dict(env_cfg) if is_gpu else cpu_env_defaults()
    gpu_i: int | None = None
    if is_gpu and args.gpu is not None:
        extra_env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        tok = str(args.gpu).split(",")[0]
        gpu_i = int(tok) if tok.isdigit() else None
    ex = make_cmd_executor(
        args.cmd,
        extra_env=extra_env,
        gate=gate,
        gate_stage=stage,
        gpu=gpu_i,
        watchdog_cfg=wd_cfg,
        watch_dir_template=args.watch_dir,
    )
    runner = run_gpu_worker if is_gpu else run_cpu_worker
    n = runner(
        q,
        ex,
        worker_id=args.worker_id,
        max_items=args.max_items,
        heartbeat_s=args.heartbeat_s,
        poll_s=args.poll_s,
        max_idle_s=args.max_idle_s,
        max_failures=args.max_failures,
        reclaim_stale_s=args.lease_s if args.reclaim_stale else None,
    )
    return {"role": args.role, "completed": n, "counts": q.counts()}


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    env_cfg = gpu_env_defaults(batch_envs=args.batch_envs, nvenc=not args.no_nvenc, zstd_level=args.zstd_level)
    if args.role == "env":
        print(json.dumps({"gpu": env_cfg, "cpu": cpu_env_defaults()}, indent=2))
        return
    q = StageQueue(Path(args.root), lease_ttl_s=args.lease_s, max_failures=args.max_failures)
    if args.role == "status":
        print(json.dumps(q.counts(), indent=2))
    elif args.role == "reclaim":
        print(json.dumps({"reclaimed": q.reclaim_stale(args.lease_s), "counts": q.counts()}, indent=2))
    elif args.role == "watchdog":
        res = WD.check_queue_health(
            q, max_stale_s=args.lease_s, reclaim=args.reclaim_stale, alert_dir=q.root / "alerts"
        )
        print(json.dumps(res, indent=2))
    elif args.role == "enqueue":
        if args.manifest is None:
            raise SystemExit("--manifest is required for --role enqueue")
        enq = q.enqueue_many(_load_manifest(args.manifest), stage=args.stage)
        print(json.dumps({**enq, "counts": q.counts()}, indent=2))
    elif args.role == "requeue-failed":
        moved = q.requeue_failed(args.bundle_id, to_stage=args.stage)
        print(json.dumps({"requeued": moved, "counts": q.counts()}, indent=2))
    else:
        print(json.dumps(_run_worker_role(args, q, env_cfg), indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
