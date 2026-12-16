"""Opt-in parallel rendering on one dedicated GPU. Each lane owns its Kit and persistent session queue."""

from __future__ import annotations

import contextlib
import fcntl
import os
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dexengine.core import capacity
from dexengine.core.machine import cpu_limit
from dexengine.record.pipeline import gate
from dexengine.record.pipeline.kit_cache import seed_cache

# Two K=4 workers, including headroom above the individual render peaks. Preserve the
# serial path for unknown devices and for larger batches with unmeasured working sets.
VRAM_PER_LANE_MIB = 18 * 1024
RAM_PER_LANE_GIB = 30


def capacity_reason(args) -> str:
    """Empty means two lanes fit the requested and measured budgets at admission time."""
    if args.max_items == 1 or args.max_stage_conc == 1:
        return "single item or slot"
    if str(args.batch_envs) not in ("auto", "1", "2", "3", "4"):
        return "unprofiled batch size"
    if cpu_limit()[0] < 10:
        return "fewer than 10 CPU threads"
    ram = gate.read_mem_snapshot()
    need = 2 * max(RAM_PER_LANE_GIB, args.need_ram_gb) + args.ram_margin_gb
    if ram.host_avail_gb < need or (ram.limit_gb and ram.limit_gb - ram.rss_gb < need):
        return "insufficient RAM"
    gpu = gate.query_gpu_snapshot(int(args.gpu))
    if gpu is None:
        return "GPU memory unknown"
    available = gpu.total_mib - gpu.used_mib - 2500
    if args.cap_vram_mib:
        available = min(available, args.cap_vram_mib)
    if available < 2 * max(VRAM_PER_LANE_MIB, args.need_vram_mib):
        return "insufficient VRAM"
    return ""


def lane_env(root: Path, index: int, *, count: int = 2) -> dict[str, str]:
    """Use a stable lane root so a warm cache survives bundle boundaries."""
    lane = root / f"lane-{index}"
    for sub in ("tmp", "xdg", "kit"):
        (lane / sub).mkdir(parents=True, exist_ok=True)
    paths = {
        "TMPDIR": str(lane / "tmp"),
        "XDG_CACHE_HOME": str(lane / "xdg"),
        "DEXENGINE_KIT_PORTABLE_ROOT": str(lane / "kit"),
    }
    if count == 1:
        return paths
    return {
        **paths,
        "COLLECT_JOB_LANES": "2",
        "V05_RENDER_THREADS": "5",
        "V05_ZSTD_THREADS": "2",
        "V05_FFMPEG_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "TORCH_NUM_THREADS": "1",
    }


def lane_pool(count: int, name: str) -> ThreadPoolExecutor:
    """Apply the process CPU budget at each pool opening, including cache preparation."""
    plan = capacity.plan("dexengine.record.pipeline.render_lanes", count)
    return ThreadPoolExecutor(max_workers=min(count, plan.workers), thread_name_prefix=name)


def admitted_count(args) -> int:
    if args.render_lanes == 1:
        return 1
    reason = capacity_reason(args)
    if not reason and capacity.plan("dexengine.record.pipeline.render_lanes", 2).workers < 2:
        reason = "insufficient CPU capacity"
    if reason:
        print(f"[RENDER_LANES] using one lane: {reason}", file=sys.stderr, flush=True)
        return 1
    return 2


@contextlib.contextmanager
def lane_environments(lane_root: Path, count: int, seed: Path | None):
    """Keep the launcher lock until all workers using these writable caches have stopped."""
    root = Path(lane_root).resolve()
    if any(ch.isspace() for ch in str(root)):
        raise SystemExit("--lane-root cannot contain whitespace in Kit arguments")
    root.mkdir(parents=True, exist_ok=True)

    def prepare(index):
        values = lane_env(root, index, count=count)
        if seed is not None:
            seed_cache(seed, Path(values["DEXENGINE_KIT_PORTABLE_ROOT"]))
        return values

    with (root / ".lanes.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if count == 1:
            yield [prepare(0)]
            return
        with lane_pool(count, "kit-cache") as pool:
            environments = list(pool.map(prepare, range(count)))
        yield environments


def run_lanes(args, queue, env, run_slot):
    """Keep caches isolated even if the available memory permits only one worker."""
    if args.role != "gpu-worker" or not str(args.gpu).isdigit():
        raise SystemExit("Render lanes and Kit cache seeds require a gpu-worker and one numeric --gpu")
    if not args.lane_root:
        raise SystemExit("Provide --lane-root for private render queues and Kit caches")
    count = admitted_count(args)
    if count == 1 and args.kit_cache_seed is None:
        return run_slot(args, queue, env)
    owner = args.worker_id or f"gpu@{socket.gethostname()}:{os.getpid()}"

    def run(index):
        from argparse import Namespace

        opts = Namespace(**vars(args))
        opts.worker_id = f"{owner}/lane-{index}"
        opts.max_items = (args.max_items + 1 - index) // 2 if args.max_items else 0
        opts.need_ram_gb = max(args.need_ram_gb, RAM_PER_LANE_GIB)
        opts.need_vram_mib = max(args.need_vram_mib, VRAM_PER_LANE_MIB)
        return run_slot(opts, queue, {**env, **environments[index]})["completed"]

    with lane_environments(args.lane_root, count, args.kit_cache_seed) as environments:
        if count == 1:
            return run_slot(args, queue, {**env, **environments[0]})
        with lane_pool(count, "render-lane") as pool:
            done = list(pool.map(run, range(count)))
    return {"role": args.role, "completed": sum(done), "lanes": done, "counts": queue.counts()}


# The original two-lane entry point remains importable by launch scripts.
run_pair = run_lanes


@contextlib.contextmanager
def persistent_executor(logs: Path, gpu: str, env: dict[str, str], gate):
    """Keep a single Kit per lane. StageQueue owns retries, persist owns process and log watchdogs."""
    from dexengine.record.session import launch, persist

    tree = Path(__file__).resolve().parents[3]
    logs.mkdir(parents=True, exist_ok=True)
    queue = None
    with contextlib.ExitStack() as stack:

        def execute(item):
            nonlocal queue
            args = ["--stage", "render_clip"]
            for key in ("dump", "seq_dir", "plan"):
                if not item.get(key):
                    raise ValueError(f"render manifest missing {key}")
                args.extend(["--" + key.replace("_", "-"), str(Path(item[key]).absolute())])
            log = logs / f"{item['bundle_id']}.{item['attempts']}.log"
            if queue is None:
                if gate is not None:
                    stack.enter_context(gate.acquire(stage="gpu", gpu=int(gpu)))
                queue = stack.enter_context(persist.worker_queue(env.get("TMPDIR")))
            start = time.perf_counter()
            try:
                rc, text = persist.run(
                    tree,
                    gpu,
                    args,
                    log,
                    queue=queue,
                    env=env,
                    stall_s=launch.persist_stall_s(),
                    timeout_s=launch.SESSION_TIMEOUT_S["render_clip"],
                )
                kind, why = launch.classify("render_clip", rc, text, "[RENDER_CLIP] DONE")
                if kind != "ok":
                    raise RuntimeError(f"{kind}: {why} ({log})")
            except BaseException:
                # A pre-start failure can leave a pending .job. Drop this private queue before any retry.
                queue = None
                stack.close()
                raise
            return {"rc": rc, "wall_s": round(time.perf_counter() - start, 2), "log": str(log)}

        yield execute
