"""Run a job list on the local machine's GPUs.

Jobs start in list order as soon as enough GPUs are free; each job sees only its GPUs (CUDA_VISIBLE_DEVICES) and
runs in its own session (so a stop reaches its whole process tree). A job's prep (Job.prep) runs first with no GPU
(CUDA_VISIBLE_DEVICES empty) while other jobs hold the GPUs; at most one prepared or preparing job waits per GPU, and
prepared jobs take the GPUs in list order. Output (prep and command) goes to `<log_dir>/<name>.log` and the exit
code to `<log_dir>/<name>.rc`. A job whose `.rc` file already says 0 is skipped, so a rerun resumes.

When ``slots_per_gpu`` is ``"auto"`` or an integer ``> 1``, single-GPU jobs can share a physical GPU (up to ``slots``
concurrent bundles per GPU, sized from detected VRAM and host RAM via ``dexengine.rl.launch.mps.detect_gpu_concurrency``
— e.g. 1 on 24–32 GiB GPUs, 2 on 48 GiB GPUs, 2–3 on 80–141 GiB GPUs) under a shared per-GPU CUDA MPS
daemon with isolated JIT caches, ``DEXENGINE_GPU_SLOTS=<slots>`` and ``slot_stagger_s`` launch spacing.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from dexengine.cluster.jobs import Job, check_unique

#: Default stagger [s] between launching concurrent bundle slots on the same physical GPU.
SLOT_STAGGER_S = 45.0


def _resolve_slots(gpus: list[str], slots_per_gpu: int | str, gpu_mode: str = "throughput") -> dict[str, int]:
    """Resolve concurrent single-GPU slots per physical GPU id from an explicit int or ``"auto"`` + ``gpu_mode``."""
    from dexengine.rl.launch import mps as MPS  # noqa: PLC0415

    mode = str(gpu_mode).strip().lower()
    if mode not in MPS.GPU_MODES:
        raise ValueError(f"gpu_mode must be one of {MPS.GPU_MODES}, got {gpu_mode!r}")
    if isinstance(slots_per_gpu, int) and not isinstance(slots_per_gpu, bool):
        if slots_per_gpu < 1:
            raise ValueError(f"slots_per_gpu must be >= 1 or 'auto', got {slots_per_gpu!r}")
        if mode == "single" and slots_per_gpu > 1:
            raise ValueError(f"gpu_mode='single' conflicts with slots_per_gpu={slots_per_gpu}")
        return dict.fromkeys(gpus, slots_per_gpu)
    raw = str(slots_per_gpu).strip().lower()
    if raw.isdigit() and int(raw) >= 1:
        n = int(raw)
        if mode == "single" and n > 1:
            raise ValueError(f"gpu_mode='single' conflicts with slots_per_gpu={n}")
        return dict.fromkeys(gpus, n)
    if raw != "auto":
        raise ValueError(f"slots_per_gpu must be >= 1 or 'auto', got {slots_per_gpu!r}")
    from dexengine.core import capacity as C  # noqa: PLC0415

    per_gpu_ram = None
    per_gpu_cpus = None
    if gpus:
        with contextlib.suppress(Exception):
            per_gpu_ram = (C.mem_limit()[0] / 2**30) / len(gpus)
        with contextlib.suppress(Exception):
            per_gpu_cpus = max(1, int(C.cpu_limit()[0]) // len(gpus))
    out = {}
    for g in gpus:
        plan = MPS.detect_gpu_concurrency(g, mode=mode, host_ram_gib=per_gpu_ram, usable_cpus=per_gpu_cpus)
        out[g] = plan.slots if plan else 1
        if plan:
            print(
                f"[cluster] GPU{g} auto concurrency (mode={plan.mode}): {plan.slots} bundle(s)/GPU x W={plan.workers} "
                f"(VRAM {plan.free_mib}/{plan.total_mib} MiB, {plan.per_slot_mib} MiB/slot)",
                flush=True,
            )
    return out


def _start_gpu_mps(gpus: list[str], slot_counts: dict[str, int]) -> dict[str, tuple[str, str, bool]]:
    """Start one shared CUDA MPS daemon per GPU that runs >= 2 concurrent slots (reuses existing pipe if set)."""
    from dexengine.rl.launch import mps as MPS  # noqa: PLC0415

    daemons: dict[str, tuple[str, str, bool]] = {}
    for g in gpus:
        if slot_counts.get(g, 1) < 2:
            continue
        if not os.environ.get("CUDA_MPS_PIPE_DIRECTORY") and not shutil.which("nvidia-cuda-mps-control"):
            slot_counts[g] = 1
            print(f"[cluster] GPU{g} nvidia-cuda-mps-control missing -> falling back to 1 slot/GPU", flush=True)
            continue
        daemons[g] = MPS._start_private_mps(g)
    return daemons


def _stop_gpu_mps(daemons: dict[str, tuple[str, str, bool]]) -> None:
    from dexengine.rl.launch import mps as MPS  # noqa: PLC0415

    for pipe, log_d, owned in daemons.values():
        MPS._stop_private_mps(pipe, log_d, owned)


def _start(
    job: Job,
    gpus: list[str],
    log_dir: Path,
    argv: tuple[str, ...] | None = None,
    extra_env: dict[str, str] | None = None,
):
    env = {**os.environ, **job.env, **(extra_env or {}), "CUDA_VISIBLE_DEVICES": ",".join(gpus)}
    log = open(log_dir / f"{job.name}.log", "ab")  # noqa: SIM115 — closed when the process ends (run_local)
    proc = subprocess.Popen(
        list(argv or job.cmd),
        env=env,
        cwd=job.workdir or None,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return proc, log


def _done(log_dir: Path, name: str) -> bool:
    f = log_dir / f"{name}.rc"
    return f.is_file() and f.read_text().strip() == "0"


def _gpu_cpu_partitions(gpus: list[str]) -> tuple[dict[str, str], int | None]:
    """Disjoint NUMA-local cpulists and per-GPU CPU budget when managing ``len(gpus) > 1`` GPUs."""
    if len(gpus) <= 1:
        return {}, None
    from dexengine.core import capacity as C  # noqa: PLC0415
    from dexengine.rl.launch import cpu_affinity as CA  # noqa: PLC0415

    per_gpu_cpus = None
    with contextlib.suppress(Exception):
        per_gpu_cpus = max(1, int(C.cpu_limit()[0]) // len(gpus))
    cpulists = CA.partition_gpu_cpus(gpus)
    for g, cl in cpulists.items():
        print(f"[cluster] GPU{g} CPU partition: {cl} ({len(CA.parse_cpulist(cl))} cores)", flush=True)
    return cpulists, per_gpu_cpus


def _slot_env(
    gpu: str,
    slot_idx: int,
    slots: int,
    log_dir: Path,
    daemon: tuple[str, str, bool] | None,
    *,
    gpu_mode: str = "throughput",
    slot_scratch: Path | None = None,
    gpu_cpus: int | None = None,
    gpu_cpulist: str | None = None,
) -> dict[str, str]:
    """Per-slot isolation env for concurrent jobs sharing one physical GPU (and explicit single-mode marker)."""
    from dexengine.rl.launch import cpu_affinity as CA  # noqa: PLC0415
    from dexengine.rl.launch import gpu_recipe  # noqa: PLC0415

    base = dict(gpu_recipe.rl_slot_env(gpu_mode, slots))
    if gpu_cpus is not None and gpu_cpus >= 1:
        base[CA.CPU_BUDGET_ENV] = str(int(gpu_cpus))
    if gpu_cpulist:
        base[CA.CPU_LIST_ENV] = gpu_cpulist
    if slots <= 1:
        return base
    # Keep per-slot TMPDIR and Triton/Inductor JIT caches on local scratch (never inside a possibly network-backed
    # --log-dir PVC/NFS, where Triton's atomic os.replace hits FileNotFoundError races under concurrent compiles).
    scratch_root = slot_scratch or Path(os.environ.get("DEXENGINE_SLOT_SCRATCH") or tempfile.gettempdir())
    sdir = scratch_root / f"g{gpu}_s{slot_idx}"
    (sdir / "tmp").mkdir(parents=True, exist_ok=True)
    (sdir / "jit").mkdir(parents=True, exist_ok=True)
    env = {
        **base,
        "BI_NEED_MIB": "0",
        "TMPDIR": str(sdir / "tmp"),
        "DEXENGINE_JIT_CACHE_DIR": str(sdir / "jit"),
    }
    if daemon:
        env["CUDA_MPS_PIPE_DIRECTORY"], env["CUDA_MPS_LOG_DIRECTORY"] = daemon[0], daemon[1]
        if daemon[2]:
            # the daemon this runner started is pinned to `gpu` and shows it as device 0; the job keeps the physical
            # id in CUDA_VISIBLE_DEVICES (VRAM queries, GPU bind) and its launcher remaps its MPS clients
            from dexengine.rl.launch import mps as MPS  # noqa: PLC0415

            env[MPS.PINNED_GPU_ENV] = gpu
    return env


def _pick_gpu_tokens(
    job: Job,
    free_tokens: list[tuple[str, int]],
    slot_counts: dict[str, int],
    last_start: dict[str, float],
    stagger: float,
) -> list[tuple[str, int]] | None:
    """Allocate GPU slot tokens for `job` (respecting per-GPU stagger for multi-slot GPUs and full GPUs for gpus>1)."""
    if job.gpus == 0:
        return []
    now = time.monotonic()
    if job.gpus == 1:
        for tok in free_tokens:
            g = tok[0]
            if slot_counts.get(g, 1) > 1 and (now - last_start.get(g, -1e9)) < stagger:
                continue
            return [tok]
        return None
    full_gpus = [
        g
        for g in dict.fromkeys(t[0] for t in free_tokens)
        if sum(1 for t in free_tokens if t[0] == g) == slot_counts.get(g, 1)
    ]
    if len(full_gpus) < job.gpus:
        return None
    chosen = set(full_gpus[: job.gpus])
    return [t for t in free_tokens if t[0] in chosen]


def _launch_ready(
    ready,
    free,
    slot_counts,
    last_start,
    slot_stagger_s,
    log,
    daemons,
    running,
    gpu_mode="throughput",
    slot_scratch: Path | None = None,
    gpu_cpulists: dict[str, str] | None = None,
    per_gpu_cpus: int | None = None,
) -> None:
    while ready and (mine := _pick_gpu_tokens(ready[0], free, slot_counts, last_start, slot_stagger_s)) is not None:
        job = ready.pop(0)
        for tok in mine:
            free.remove(tok)
        my_gpus = list(dict.fromkeys(g for g, _ in mine))
        my_cl = (gpu_cpulists or {}).get(my_gpus[0]) if len(my_gpus) == 1 else None
        my_cpus = per_gpu_cpus
        if my_cl:
            from dexengine.rl.launch import cpu_affinity as CA  # noqa: PLC0415

            share = sum(1 for v in (gpu_cpulists or {}).values() if v == my_cl)
            sliced = max(1, len(CA.parse_cpulist(my_cl)) // max(1, share))
            my_cpus = min(sliced, per_gpu_cpus) if per_gpu_cpus is not None else sliced
        extra = (
            _slot_env(
                my_gpus[0],
                mine[0][1],
                slot_counts[my_gpus[0]],
                log,
                daemons.get(my_gpus[0]),
                gpu_mode=gpu_mode,
                slot_scratch=slot_scratch,
                gpu_cpus=my_cpus,
                gpu_cpulist=my_cl,
            )
            if len(my_gpus) == 1
            else {}
        )
        for g in my_gpus:
            last_start[g] = time.monotonic()
        running[job.name] = (*_start(job, my_gpus, log, extra_env=extra), mine)


def _poll_step(jobs, todo, prepping, ready, running, free, ahead, log, end) -> None:
    while todo and (not todo[0].prep or len(prepping) + sum(bool(j.prep) for j in ready) < ahead):
        job = todo.pop(0)
        if job.prep:
            prepping[job.name] = (*_start(job, [], log, job.prep), job)
        else:
            ready.append(job)
    for name, (proc, fh, job) in list(prepping.items()):
        if (rc := proc.poll()) is not None:
            fh.close()
            del prepping[name]
            if rc:
                end(name, rc)
            else:
                ready.append(job)
                ready.sort(key=jobs.index)
    for name, (proc, fh, mine) in list(running.items()):
        if (rc := proc.poll()) is not None:
            fh.close()
            end(name, rc)
            free += mine
            del running[name]


def run_local(
    jobs: list[Job],
    gpus: list[str],
    log_dir: str | os.PathLike,
    poll_s: float = 2.0,
    *,
    slots_per_gpu: int | str = 1,
    slot_stagger_s: float = SLOT_STAGGER_S,
    gpu_mode: str = "throughput",
) -> dict[str, int]:
    """Run `jobs` on the GPU ids `gpus` (CPU-only jobs need no GPU) → {job name: exit code}.

    A job asking for more GPUs than `gpus` holds raises before anything starts. SIGTERM/SIGINT stop the running jobs
    (their sessions get SIGTERM) and return the codes collected so far."""
    jobs = check_unique(list(jobs))
    if bad := [j.name for j in jobs if j.gpus > len(gpus)]:
        raise ValueError(f"jobs {bad} need more GPUs than the {len(gpus)} given")
    log = Path(log_dir)
    log.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not _done(log, j.name)]
    rcs = {j.name: 0 for j in jobs if j not in todo}
    slot_counts = _resolve_slots(gpus, slots_per_gpu, gpu_mode=gpu_mode)
    gpu_cpulists, per_gpu_cpus = _gpu_cpu_partitions(gpus)
    daemons = _start_gpu_mps(gpus, slot_counts)
    slot_scratch: Path | None = None
    if any(s > 1 for s in slot_counts.values()):
        base_scratch = os.environ.get("DEXENGINE_SLOT_SCRATCH") or None
        if base_scratch:
            Path(base_scratch).mkdir(parents=True, exist_ok=True)
        slot_scratch = Path(tempfile.mkdtemp(prefix=f"dex_slots_{os.getpid()}_", dir=base_scratch))
        print(f"[SLOT_SCRATCH] {slot_scratch}", flush=True)
    free: list[tuple[str, int]] = [
        (g, s) for s in range(max(slot_counts.values(), default=0)) for g in gpus if s < slot_counts[g]
    ]
    ahead = max(1, len(free))
    prepping, ready, running, last_start, stop = {}, [], {}, {}, []
    old = {s: signal.signal(s, lambda *_: stop.append(1)) for s in (signal.SIGTERM, signal.SIGINT)}

    def end(name: str, rc: int) -> None:
        (log / f"{name}.rc").write_text(f"{rc}\n")
        rcs[name] = rc

    try:
        while (todo or prepping or ready or running) and not stop:
            _poll_step(jobs, todo, prepping, ready, running, free, ahead, log, end)
            _launch_ready(
                ready,
                free,
                slot_counts,
                last_start,
                slot_stagger_s,
                log,
                daemons,
                running,
                gpu_mode,
                slot_scratch,
                gpu_cpulists,
                per_gpu_cpus,
            )
            time.sleep(poll_s if running or prepping or ready else 0)
    finally:
        for proc, fh, _ in (*running.values(), *prepping.values()):
            fh.close()
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
        _stop_gpu_mps(daemons)
        if slot_scratch is not None:
            shutil.rmtree(slot_scratch, ignore_errors=True)
        for s, h in old.items():
            signal.signal(s, h)
    return rcs
