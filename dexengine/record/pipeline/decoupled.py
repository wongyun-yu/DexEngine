"""Command-line entry point for Stage 4 preparation and GPU workers.

Use stage_queue for durable job state, gate for resource admission and render_lanes for Kit reuse.
A custom command runs in its own process group with an optional progress watchdog.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from dexengine.record.augment.policy import BAKE_VARIANT_S
from dexengine.record.pipeline import gate as GATE
from dexengine.record.pipeline import watchdog as WD
from dexengine.record.pipeline.stage_queue import (
    DEFAULT_LEASE_TTL_S,
    DEFAULT_MAX_FAILURES,
    LeaseHeartbeat,
    StageQueue,
)
from dexengine.record.pipeline.stage_queue import (
    STAGES as STAGES,
)
from dexengine.record.pipeline.stage_queue import (
    bundle_group_key as bundle_group_key,
)

#: CPU-only stages routed to CPU workers so GPU workers stay saturated back-to-back on rollout + render.
CPU_ONLY_STAGES = ("f0_prejudge", "cells", "place_gen", "bake", "lerobot:stats")


def cpu_env_defaults(*, bake_variant_s: int = BAKE_VARIANT_S, omp_threads: int = 2) -> dict[str, str]:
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
    aug_rooms: bool = True,
    photometric: bool = True,
    aug_domains: str = "all",
    aug_room_id: str = "",
) -> dict[str, str]:
    """Recommended v0.7 GPU worker env (batched TiledCamera + NVENC + zstd-6 + Beautify + 40-scene rooms/photo)."""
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
    out = {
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
        "V07_AUG_ROOMS": "1" if aug_rooms else "0",
        "V07_PHOTOMETRIC": "1" if photometric else "0",
        "V07_AUG_DOMAINS": str(aug_domains or "all"),
    }
    if aug_room_id:
        out["V07_AUG_ROOM_ID"] = str(aug_room_id)
    return out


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
        monitor = contextlib.nullcontext()
        if watchdog_cfg is not None:
            import dataclasses

            cfg = dataclasses.replace(
                watchdog_cfg,
                watch_dirs=_resolve_watch_dirs(watch_dir_template, item) or watchdog_cfg.watch_dirs,
                gpu=gpu if watchdog_cfg.gpu is None else watchdog_cfg.gpu,
            )
            monitor = WD.ProgressWatchdog(cfg, bundle_id=str(item.get("bundle_id", "job")), proc=proc)
        with monitor as wd:
            try:
                rc = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                grace = watchdog_cfg.kill_grace_s if watchdog_cfg else WD.DEFAULT_KILL_GRACE_S
                WD.terminate_process_group(proc, grace_s=grace)
                raise
        wd_alert = wd.alert if wd else None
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
        slot = gate.acquire(stage=gate_stage, gpu=gpu) if gate is not None else contextlib.nullcontext()
        with slot:
            return _run_proc(cmd, env, item)

    return _exec


def _run_worker_loop(
    q: StageQueue,
    *,
    stage: str,
    work_fn,
    complete_fn,
    worker_id: str | None = None,
    max_items: int = 0,
    heartbeat_s: float = 60.0,
    poll_s: float = 0.0,
    max_idle_s: float = 0.0,
    max_failures: int = DEFAULT_MAX_FAILURES,
    reclaim_stale_s: float | None = None,
) -> int:
    done = 0
    idle_since: float | None = None
    claims = q.worker_claims(stage, worker_id)
    while not max_items or done < max_items:
        item = next(claims)
        if item is None and reclaim_stale_s is not None and reclaim_stale_s > 0:
            reclaimed = q.reclaim_stale(lease_s=reclaim_stale_s)
            if reclaimed["cpu"] or reclaimed["gpu"]:
                item = next(claims)
        if item is None:
            if poll_s <= 0:
                break
            idle_since = idle_since or time.time()
            if max_idle_s > 0 and time.time() - idle_since >= max_idle_s:
                break
            time.sleep(poll_s)
            continue
        idle_since = None
        bid = item["bundle_id"]
        try:
            with LeaseHeartbeat(q, stage, bid, interval_s=heartbeat_s):
                meta = work_fn(item) or {}
        except BaseException as exc:
            q.fail_or_retry(stage, bid, f"{type(exc).__name__}: {exc}", max_failures=max_failures)
            if not isinstance(exc, Exception):
                raise
        else:
            # A failure publishing or releasing a claim must not run the work a second time.
            # Propagate storage errors and let recovery inspect the state on disk.
            complete_fn(bid, meta)
            done += 1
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
        work_fn=prep_fn,
        complete_fn=q.complete_cpu,
        worker_id=worker_id,
        max_items=max_items,
        heartbeat_s=heartbeat_s,
        poll_s=poll_s,
        max_idle_s=max_idle_s,
        max_failures=max_failures,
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
        work_fn=gpu_fn,
        complete_fn=q.complete_gpu,
        worker_id=worker_id,
        max_items=max_items,
        heartbeat_s=heartbeat_s,
        poll_s=poll_s,
        max_idle_s=max_idle_s,
        max_failures=max_failures,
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
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--cmd", help="Command template for cpu-worker/gpu-worker (supports {bundle_id}, {hand}, ...)")
    mode.add_argument("--persistent-render", action="store_true", help="Reuse Kit for dump/seq_dir/plan items")
    ap.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES override for gpu-worker")
    ap.add_argument("--render-lanes", type=int, choices=(1, 2), default=1, help="Render-only commands per GPU")
    ap.add_argument("--lane-root", type=Path, help="Dedicated per-GPU scratch for persistent queues and Kit caches")
    ap.add_argument("--kit-cache-seed", type=Path, help="Copy shader caches from a completed compatible Kit run")
    ap.add_argument(
        "--batch-envs",
        default="auto",
        help="V05_BATCH_ENVS K for v0.6 batched rendering ('auto' or integer, default auto)",
    )
    ap.add_argument("--no-nvenc", action="store_true", help="Disable V05_NVENC hardware encoding in gpu-worker env")
    ap.add_argument(
        "--zstd-level", type=int, default=6, help="V05_DEPTH_ZSTD_LEVEL lossless compression level (default 6)"
    )
    ap.add_argument("--no-aug-rooms", action="store_true", help="Disable V07_AUG_ROOMS 40-scene rooms in gpu-worker")
    ap.add_argument("--no-photometric", action="store_true", help="Disable V07_PHOTOMETRIC color grading in gpu-worker")
    ap.add_argument("--aug-domains", default="all", help="V07_AUG_DOMAINS domain filter (default 'all')")
    ap.add_argument("--aug-room-id", default="", help="Pin a specific V07_AUG_ROOM_ID scene")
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
                account_reserved_ram=args.render_lanes > 1,
                timeout_s=args.lease_s if args.render_lanes > 1 else 0.0,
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
    if not args.cmd and not args.persistent_render:
        raise SystemExit(f"--cmd is required for --role {args.role} unless using --persistent-render")
    is_gpu = args.role == "gpu-worker"
    stage = "gpu" if is_gpu else "cpu"
    gate, wd_cfg = _make_gate_and_wd(args, stage, q.root)
    extra_env = dict(env_cfg) if is_gpu else cpu_env_defaults()
    gpu_i: int | None = None
    if is_gpu and args.gpu is not None:
        extra_env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        tok = str(args.gpu).split(",")[0]
        gpu_i = int(tok) if tok.isdigit() else None
    if args.persistent_render:
        from dexengine.record.pipeline.render_lanes import persistent_executor

        if not is_gpu or not str(args.gpu).isdigit():
            raise SystemExit("--persistent-render requires --role gpu-worker and a single numeric --gpu")
        if wd_cfg is not None:
            raise SystemExit("Use V05_PERSIST_STALL_S for --persistent-render. Process watchdog flags require --cmd.")
        executor = persistent_executor(q.root / "render_logs", args.gpu, extra_env, gate)
    else:
        executor = contextlib.nullcontext(
            make_cmd_executor(
                args.cmd,
                extra_env=extra_env,
                gate=gate,
                gate_stage=stage,
                gpu=gpu_i,
                watchdog_cfg=wd_cfg,
                watch_dir_template=args.watch_dir,
            )
        )
    runner = run_gpu_worker if is_gpu else run_cpu_worker
    with executor as ex:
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
    env_cfg = gpu_env_defaults(
        batch_envs=args.batch_envs,
        nvenc=not args.no_nvenc,
        zstd_level=args.zstd_level,
        aug_rooms=not args.no_aug_rooms,
        photometric=not args.no_photometric,
        aug_domains=args.aug_domains,
        aug_room_id=args.aug_room_id,
    )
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
        if args.render_lanes == 2 or args.kit_cache_seed is not None:
            from dexengine.record.pipeline.render_lanes import run_lanes

            result = run_lanes(args, q, env_cfg, _run_worker_role)
        else:
            result = _run_worker_role(args, q, env_cfg)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
