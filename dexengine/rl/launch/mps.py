"""Intra-GPU CUDA MPS split-and-merge launcher (`MPS_WORKERS=2`): splits one training run (`NE`) into `W` synchronized
workers (`NE // W` each, same `MB`, global batch identical) on ONE physical GPU under a private CUDA MPS daemon.

Rank 0 writes the standard training log (`launch.log`), checkpoints and W&B; ranks `1..W-1` write
`<stem>_rank<r>.log`. PhysX buffer overflows are checked across every rank's log. Private MPS sockets live under a
short `/tmp/dex_mps_*` path (below the 108-byte AF_UNIX sun_path limit) and are torn down in `finally`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path

from dexengine.rl.launch.recipe import RecipeError

#: Stagger (seconds) between launching consecutive workers so Isaac Kit / GPU foundation init does not contend.
LAUNCH_STAGGER_S = 1.5
#: Grace period (seconds) to let peer ranks exit after one rank fails before terminating their process groups.
FAIL_FAST_GRACE_S = 10.0
#: Minimum single-slot free GPU VRAM (MiB) to auto-select MPS_WORKERS=4 instead of 2. With adaptive `object_pin.py`
#: chunking eliminating the 1.9–3.7 GiB/worker startup cache spike, 32 GiB GPUs (~32,607 MiB total) fit 1×W=4 cleanly
#: across all datasets while 24 GiB GPUs (~24,576 MiB) stay at 1×W=2. Multi-bundle throughput packing (slots>=2 on
#: >= 48 GiB GPUs) runs W=2 per slot unless overridden explicitly.
VRAM_4W_FREE_MIB = 28000
#: Minimum host RAM (GiB) per GPU slot to auto-select W=4 instead of W=2 (W=4 measured ~27–33 GiB Python RSS).
RAM_4W_GIB = 32.0
#: Empirical single-bundle W=2 VRAM footprint (MiB) for multi-bundle-per-GPU slot planning (>= 48 GiB GPUs pick 2×W=2).
SLOT_VRAM_MIB = 20500
#: Empirical single-bundle W=2 host RSS (GiB) with TORCHINDUCTOR_COMPILE_THREADS=1 (measured 25.2 GiB on 48 GiB pods;
#: 2xW=2 peaked at 50.3 GiB inside a 90 GiB pod vs 107.3 GiB before disabling Inductor's 32x SubprocPool forks).
SLOT_RAM_GIB = 28.0
VRAM_UTIL_FRAC = 0.90
RAM_UTIL_FRAC = 0.85
#: Cap auto slots/GPU at 2 (2×W=2) across 48/80/96+ GiB GPUs until 80/96 GiB multi-slot scaling is empirically measured.
MAX_AUTO_SLOTS = 2
SLOTS_ENV = "DEXENGINE_GPU_SLOTS"
#: Explicit GPU scheduling mode: ``single`` (lowest single-bundle latency, slots=1) vs ``throughput`` (multi-bundle
#: campaign pipeline, packing up to 2xW=2 on >= 48 GiB GPUs with >= 66 GiB RAM/GPU).
GPU_MODES = ("throughput", "single")
GPU_MODE_ENV = "DEXENGINE_GPU_MODE"
MARK = "[MPS_LAUNCH]"
PIPE_ENV = "CUDA_MPS_PIPE_DIRECTORY"
#: Set by whoever hands a launch a shared MPS daemon it started pinned to one physical GPU (the cluster runner's
#: per-GPU daemon, `_start_private_mps`): the physical id of that GPU. Such a daemon shows its clients one device,
#: number 0, so a client that asks for the physical id finds no GPU.
PINNED_GPU_ENV = "DEXENGINE_MPS_PINNED_GPU"


def default_gpu_mode(slots: int = 1) -> str:
    """Single owner of the implicit GPU scheduling mode: ``throughput`` when sharing ``slots>=2``, else ``single``."""
    return "throughput" if int(slots) >= 2 else "single"


def _rl_memory_defaults() -> dict[str, str]:
    from dexengine.rl.launch.process import RL_MEMORY_ENV_DEFAULTS  # noqa: PLC0415

    return RL_MEMORY_ENV_DEFAULTS


@dataclasses.dataclass(frozen=True)
class GpuConcurrency:
    """Resolved per-GPU bundle concurrency: ``slots`` independent bundles x ``workers`` MPS ranks per bundle."""

    slots: int
    workers: int
    per_slot_mib: int
    total_mib: int
    free_mib: int
    mode: str


def gpu_slots_from_env(environ: dict | None = None) -> int:
    """Concurrent bundles sharing this GPU declared by DEXENGINE_GPU_SLOTS (default 1)."""
    env = os.environ if environ is None else environ
    raw = str(env.get(SLOTS_ENV, "")).strip()
    if raw.isdigit() and int(raw) >= 1:
        return int(raw)
    return 1


def gpu_mode_from_env(environ: dict | None = None, *, slots: int | None = None) -> str:
    """Resolve ``DEXENGINE_GPU_MODE`` (``single`` | ``throughput``); raises ``RecipeError`` on unknown values."""
    env = os.environ if environ is None else environ
    raw = str(env.get(GPU_MODE_ENV, "")).strip().lower()
    if not raw:
        return default_gpu_mode(gpu_slots_from_env(env) if slots is None else slots)
    if raw not in GPU_MODES:
        raise RecipeError(f"{MARK} {GPU_MODE_ENV}={raw!r} — must be one of {GPU_MODES}")
    return raw


def _single_bundle_workers(
    per_slot_mib: int,
    ne: int,
    *,
    host_ram_gib: float | None = None,
    usable_cpus: int | None = None,
) -> int:
    """Empirically optimal single-bundle MPS worker count for NE envs on one GPU.

    Across 32 GiB and 48 GiB GPUs (NE=4096, both 11.5 vCPU and 23 vCPU), W=4 (4x1024 envs) is the wall-time minimum:
    W=8 (+2.6–5.9% slower) and W=16 (+30%+ slower) degrade from smaller per-worker PhysX grids, MPS context switching,
    and serialized Rank-0 PPO updates, while using 1.5–2.6x more host RAM.
    """
    ram_ok = host_ram_gib is None or host_ram_gib >= RAM_4W_GIB
    cpu_ok = usable_cpus is None or usable_cpus >= 4
    if ne >= 2048 and ne % 4 == 0 and per_slot_mib >= VRAM_4W_FREE_MIB and ram_ok and cpu_ok:
        return 4
    if ne % 2 == 0 and ne >= 2:
        return 2
    return 1


def plan_gpu_concurrency(
    total_mib: int,
    free_mib: int | None = None,
    *,
    mode: str = "throughput",
    host_ram_gib: float | None = None,
    usable_cpus: int | None = None,
    ne: int = 4096,
    slot_vram_mib: int = SLOT_VRAM_MIB,
    slot_ram_gib: float = SLOT_RAM_GIB,
    max_slots: int = MAX_AUTO_SLOTS,
) -> GpuConcurrency:
    """Choose ``(bundles_per_gpu, mps_workers)`` from live GPU VRAM, host RAM, usable vCPUs, and explicit ``mode``.

    - ``mode="single"`` (single-bundle lowest latency; always ``slots=1``):
      - 24 GiB GPUs -> 1 bundle x W=2
      - >= 32 GiB GPUs (32 / 48 / 80 / 96+ GiB) with >= 32 GiB RAM & >= 4 vCPU -> 1 bundle x W=4
    - ``mode="throughput"`` (large-scale multi-bundle campaign pipeline):
      - 24 GiB GPUs -> 1 bundle x W=2
      - 32 GiB GPUs -> 1 bundle x W=4 (2.03x speedup; safe across all datasets with adaptive object_pin)
      - 48 GiB GPUs with >= 66 GiB RAM/GPU -> 2 bundles x W=2 (2.51x cluster throughput; falls back to 1xW=4 when RAM
        or per-slot VRAM is tight)
      - 80 / 96+ GiB GPUs -> conservative 2 bundles x W=2 default until empirically tuned (override via
        --slots-per-gpu / --mps-workers)
    """
    mode_norm = str(mode).strip().lower()
    if mode_norm not in GPU_MODES:
        raise ValueError(f"mode must be one of {GPU_MODES}, got {mode!r}")
    eff_free = int(total_mib) if free_mib is None else max(0, int(free_mib))
    if mode_norm == "single":
        slots = 1
    else:
        vram_slots = max(1, int(total_mib * VRAM_UTIL_FRAC) // max(1, int(slot_vram_mib)))
        slots = min(vram_slots, max(1, int(max_slots)))
        if host_ram_gib is not None and slot_ram_gib > 0:
            ram_slots = max(1, int((host_ram_gib * RAM_UTIL_FRAC) // slot_ram_gib))
            slots = min(slots, ram_slots)
    per_slot_mib = min(eff_free, int(total_mib) // slots)
    if slots == 1:
        workers = _single_bundle_workers(per_slot_mib, ne, host_ram_gib=host_ram_gib, usable_cpus=usable_cpus)
    elif ne % 2 == 0 and ne >= 2:
        workers = 2
    else:
        workers = 1
    return GpuConcurrency(
        slots=slots,
        workers=workers,
        per_slot_mib=per_slot_mib,
        total_mib=int(total_mib),
        free_mib=eff_free,
        mode=mode_norm,
    )


def detect_gpu_concurrency(
    gpu: str,
    *,
    mode: str = "throughput",
    host_ram_gib: float | None = None,
    usable_cpus: int | None = None,
    ne: int = 4096,
    **kwargs,
) -> GpuConcurrency | None:
    """Detect GPU VRAM via nvidia-smi and return the recommended ``GpuConcurrency`` (None if unreadable)."""
    vram = _gpu_vram_mib(gpu)
    if vram is None:
        return None
    return plan_gpu_concurrency(
        vram[0], vram[1], mode=mode, host_ram_gib=host_ram_gib, usable_cpus=usable_cpus, ne=ne, **kwargs
    )


def _gpu_vram_mib(gpu: str) -> tuple[int, int] | None:
    """Query ``(total_mib, free_mib)`` via one fast nvidia-smi call (None if unavailable)."""
    if not gpu or "," in gpu or not shutil.which("nvidia-smi"):
        return None
    try:
        r = subprocess.run(
            ["nvidia-smi", "-i", gpu, "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return None
        total, used = (int(x) for x in r.stdout.strip().splitlines()[0].split(",")[:2])
        return total, max(0, total - used)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def auto_workers_for_gpu(
    gpu: str,
    argv: list[str],
    default_w: int,
    gpu_vram: tuple[int, int] | None = None,
    *,
    slots: int | None = None,
    mode: str | None = None,
) -> int:
    """Pick W=4 vs W=2 from live free GPU VRAM, mode, and concurrent bundle slots when NE>=2048 is divisible by 4."""
    if default_w != 2 or "--num_envs" not in argv:
        return default_w
    ne = int(argv[argv.index("--num_envs") + 1])
    if ne < 2048 or ne % 4 != 0:
        return default_w
    vram = gpu_vram if gpu_vram is not None else _gpu_vram_mib(gpu)
    if vram is None:
        return default_w
    total_mib, free_mib = vram
    n_slots = max(1, gpu_slots_from_env() if slots is None else int(slots))
    eff_mode = gpu_mode_from_env(slots=n_slots) if mode is None else mode
    eff_mib = min(free_mib, total_mib // n_slots) if n_slots > 1 else free_mib
    slot_note = f" (slots={n_slots}, {eff_mib} MiB/slot)" if n_slots > 1 else ""
    if n_slots == 1 and eff_mib >= VRAM_4W_FREE_MIB:
        print(
            f"{MARK} GPU{gpu} mode={eff_mode} VRAM {free_mib}/{total_mib} MiB free{slot_note} "
            f"(>= {VRAM_4W_FREE_MIB} MiB) -> auto MPS_WORKERS=4 (4 x {ne // 4} envs)",
            flush=True,
        )
        return 4
    reason = f"slots={n_slots} >= 2" if n_slots > 1 else f"< {VRAM_4W_FREE_MIB} MiB"
    print(
        f"{MARK} GPU{gpu} mode={eff_mode} VRAM {free_mib}/{total_mib} MiB free{slot_note} ({reason}) -> "
        f"auto MPS_WORKERS=2 (2 x {ne // 2} envs)",
        flush=True,
    )
    return 2


def resolve_auto_workers(launch, gpu_vram: tuple[int, int] | None = None) -> int:
    """Resolve VRAM-based default W=2/4 once per launch (never overrides explicit MPS_WORKERS)."""
    w = int(launch.mps_workers)
    explicit = getattr(launch, "mps_workers_explicit", False)
    resolved = getattr(launch, "mps_workers_resolved", False)
    if w > 1 and not explicit and not resolved:
        gpu = launch.process_env.get("CUDA_VISIBLE_DEVICES", "")
        env_src = getattr(launch, "env", None) or {}
        slots = gpu_slots_from_env(env_src) if SLOTS_ENV in env_src else None
        mode = gpu_mode_from_env(env_src) if GPU_MODE_ENV in env_src else None
        w = auto_workers_for_gpu(gpu, launch.argv, w, gpu_vram=gpu_vram, slots=slots, mode=mode)
        launch.mps_workers = w
        launch.mps_workers_resolved = True
    return w


def resolve_request_workers(plan, manifest_path: Path, gpu_vram: tuple[int, int] | None = None) -> int:
    """Resolve and lock ``plan.req.mps_workers`` once before writing ``<out>_cmd.txt`` so retries keep the same W."""
    from dexengine.rl.launch import records  # noqa: PLC0415

    req = plan.req
    w = int(req.mps_workers or 1)
    if req.mps_workers_explicit or req.mps_workers_resolved:
        req.mps_workers_resolved = True
        return w
    ne = int(plan.values["NE"])
    prev = records.recorded_mps_workers(manifest_path)
    if prev is not None and ne % prev == 0:
        if prev != w:
            print(f"{MARK} reusing recorded MPS_WORKERS={prev} from {manifest_path.name}", flush=True)
        req.mps_workers = prev
        req.mps_workers_resolved = True
        return prev
    if w > 1:
        if ne % w != 0:
            w = 1
        else:
            slots = gpu_slots_from_env(req.env) if SLOTS_ENV in req.env else None
            mode = gpu_mode_from_env(req.env) if GPU_MODE_ENV in req.env else None
            w = auto_workers_for_gpu(req.gpu, ["--num_envs", str(ne)], w, gpu_vram=gpu_vram, slots=slots, mode=mode)
        req.mps_workers = w
    req.mps_workers_resolved = True
    return w


def worker_argv(argv: list[str], workers: int, rank: int) -> list[str]:
    """Per-rank trainer argv: halves `--num_envs` by `workers` (exact division required) and offsets `--seed` by
    `rank`. `--mini_batches` stays unchanged so global minibatch size and optimizer step count stay identical. Does
    not add `--distributed` to AppLauncher (whose `multi_gpu=False` forces Vulkan activeGpu=0 and breaks GPU >= 1);
    skrl activates distributed PPO directly from `WORLD_SIZE`/`RANK`/`LOCAL_RANK`."""
    out = list(argv)
    if "--num_envs" not in out:
        raise RecipeError(f"{MARK} --num_envs missing from trainer argv")
    ne_idx = out.index("--num_envs") + 1
    ne = int(out[ne_idx])
    if ne % workers != 0 or ne // workers < 1:
        raise RecipeError(f"{MARK} NE={ne} must be evenly divisible by MPS_WORKERS={workers}")
    out[ne_idx] = str(ne // workers)
    if "--seed" in out:
        s_idx = out.index("--seed") + 1
        out[s_idx] = str(int(out[s_idx]) + rank)
    return out


def rank_log(base_log: Path, rank: int) -> Path:
    """Log file of rank `rank`: rank 0 owns `base_log`, higher ranks write `<stem>_rank<r><suffix>`."""
    return base_log if rank == 0 else base_log.with_name(f"{base_log.stem}_rank{rank}{base_log.suffix}")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def client_visible_devices(gpu: str, *, owned: bool = False, environ: dict | None = None) -> str:
    """CUDA_VISIBLE_DEVICES of a process that is a client of the launch's MPS daemon, for the launch's physical ``gpu``.

    A daemon pinned to one physical GPU shows it as device 0: the launch's own private daemon (``owned``) and a shared
    daemon whose starter says so through ``PINNED_GPU_ENV``. Any other daemon (a host-wide one in
    ``CUDA_MPS_PIPE_DIRECTORY``) and no daemon keep the host's numbering. A ``PINNED_GPU_ENV`` without a pipe, or
    naming another GPU than the launch's, dies."""
    env = os.environ if environ is None else environ
    pinned = str(env.get(PINNED_GPU_ENV, "")).strip()
    if not pinned:
        return "0" if owned and gpu else gpu
    if not str(env.get(PIPE_ENV, "")).strip():
        raise RecipeError(f"{MARK} {PINNED_GPU_ENV}={pinned} without {PIPE_ENV}: it names the GPU of a shared daemon")
    if pinned != gpu:
        raise RecipeError(
            f"{MARK} {PINNED_GPU_ENV}={pinned} but this launch's GPU is {gpu!r}: the shared MPS daemon serves "
            "another GPU"
        )
    print(f"{MARK} shared MPS daemon pins GPU{gpu} as its device 0 -> client CUDA_VISIBLE_DEVICES=0", flush=True)
    return "0"


def _start_private_mps(gpu: str) -> tuple[str, str, bool]:
    """Ensure an MPS daemon is running: reuse an existing `CUDA_MPS_PIPE_DIRECTORY` if set, else start a private
    per-GPU short-path daemon under `/tmp/dex_mps_<pid>_<ts>` pinned to `CUDA_VISIBLE_DEVICES=gpu` so other GPUs on
    the host are never touched."""
    existing = os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "").strip()
    if existing and Path(existing, "control").exists():
        log_dir = os.environ.get("CUDA_MPS_LOG_DIRECTORY", existing)
        print(f"{MARK} reusing existing CUDA MPS pipe {existing}", flush=True)
        return existing, log_dir, False
    if not shutil.which("nvidia-cuda-mps-control"):
        raise RecipeError(f"{MARK} nvidia-cuda-mps-control not found in PATH — cannot start MPS_WORKERS > 1")
    for attempt in range(2):
        tag = f"dex_mps_{os.getpid()}_{int(time.time())}_{attempt}"
        pipe_dir, log_dir = f"/tmp/{tag}_p", f"/tmp/{tag}_l"
        Path(pipe_dir).mkdir(parents=True, exist_ok=True)
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        daemon_env = dict(os.environ)
        if gpu:
            daemon_env["CUDA_VISIBLE_DEVICES"] = gpu
        daemon_env["CUDA_MPS_PIPE_DIRECTORY"] = pipe_dir
        daemon_env["CUDA_MPS_LOG_DIRECTORY"] = log_dir
        r = subprocess.run(["nvidia-cuda-mps-control", "-d"], env=daemon_env, capture_output=True, text=True)
        if r.returncode == 0:
            time.sleep(1.0)
            print(f"{MARK} started private CUDA MPS daemon GPU={gpu} pipe={pipe_dir}", flush=True)
            return pipe_dir, log_dir, True
        ctrl_log = ""
        for p in sorted(Path(log_dir).glob("*.log")):
            ctrl_log += f" [{p.name}: {p.read_text(errors='replace').strip()}]"
        shutil.rmtree(pipe_dir, ignore_errors=True)
        shutil.rmtree(log_dir, ignore_errors=True)
        if attempt == 0:
            time.sleep(1.5)
            continue
        detail = f"{r.stderr.strip()}{ctrl_log}".strip()
        raise RecipeError(f"{MARK} nvidia-cuda-mps-control -d failed (rc={r.returncode}): {detail}")
    raise RecipeError(f"{MARK} nvidia-cuda-mps-control -d failed")


def _stop_private_mps(pipe_dir: str, log_dir: str, owned: bool) -> None:
    if not owned:
        return
    env = {**os.environ, "CUDA_MPS_PIPE_DIRECTORY": pipe_dir, "CUDA_MPS_LOG_DIRECTORY": log_dir}
    subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=env, capture_output=True)
    time.sleep(0.5)
    shutil.rmtree(pipe_dir, ignore_errors=True)
    shutil.rmtree(log_dir, ignore_errors=True)


def _available_cpus() -> int:
    """Cgroup-aware CPU limit (respects k8s cpu.max such as 11.5 vCPU), falling back to os.cpu_count()."""
    try:
        from dexengine.core import capacity as C  # noqa: PLC0415

        return max(1, int(C.cpu_limit()[0]))
    except Exception:  # noqa: BLE001 — fallback when running in stripped test environments
        return max(1, os.cpu_count() or 8)


def _worker_env(
    base_env: dict,
    *,
    workers: int,
    rank: int,
    gpu: str,
    port: int,
    pipe_dir: str,
    log_dir: str,
    tmp: Path,
    cpu_budget: int | None = None,
) -> dict:
    """Full environment for worker `rank`: same GPU (`LOCAL_RANK=0`), gloo MPS flag, persistent JIT caches."""
    from dexengine.rl.launch import cpu_affinity as CA  # noqa: PLC0415

    slots = max(1, gpu_slots_from_env(base_env))
    if cpu_budget is None:
        raw_b = str(base_env.get(CA.CPU_BUDGET_ENV, "")).strip()
        avail = int(raw_b) if raw_b.isdigit() and int(raw_b) >= 1 else _available_cpus()
    else:
        avail = max(1, int(cpu_budget))
    threads = CA.rl_worker_threads(avail, workers, slots) if CA.rl_threads_enabled(base_env) else {}
    g_tag = (gpu or "0").replace(",", "_")
    cache_root = (
        Path(base_env.get("DEXENGINE_JIT_CACHE_DIR") or (Path.home() / ".cache" / "dexengine"))
        / f"mps_g{g_tag}_r{rank}"
    )
    ind_dir = cache_root / "inductor"
    ind_dir.mkdir(parents=True, exist_ok=True)
    # Keep Warp's versioned user cache or the caller's WARP_CACHE_PATH.
    # Cluster slots use scratch that can disappear after a single job.
    env = dict(base_env)
    env.update(
        CUDA_MPS_PIPE_DIRECTORY=pipe_dir,
        CUDA_MPS_LOG_DIRECTORY=log_dir,
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        WORLD_SIZE=str(workers),
        RANK=str(rank),
        LOCAL_RANK="0",
        DEXENGINE_INTRA_GPU_MPS="1",
        **threads,
        TMPDIR=str(tmp),
        TORCHINDUCTOR_CACHE_DIR=str(ind_dir),
        TORCHINDUCTOR_FX_GRAPH_CACHE="1",
        TORCHINDUCTOR_AUTOGRAD_CACHE="1",
        TORCHINDUCTOR_COMPILE_THREADS=base_env.get(
            "TORCHINDUCTOR_COMPILE_THREADS",
            _rl_memory_defaults()["TORCHINDUCTOR_COMPILE_THREADS"],
        ),
    )
    return env


def _wait_all(procs: list[tuple[int, subprocess.Popen, Path]]) -> dict[int, int]:
    """Wait for all workers; if any worker exits early (non-zero, or rank 0 ahead of stuck peers), stop siblings."""
    done: dict[int, int] = {}
    fail_t: float | None = None
    zero_t: float | None = None
    while len(done) < len(procs):
        for rank, p, _lp in procs:
            if rank in done:
                continue
            rc = p.poll()
            if rc is not None:
                done[rank] = rc
                print(f"{MARK} rank {rank} exited rc={rc}", flush=True)
                if rc != 0 and fail_t is None:
                    fail_t = time.time()
                elif rc == 0 and zero_t is None:
                    zero_t = time.time()
        grace_hit = (fail_t is not None and time.time() - fail_t > FAIL_FAST_GRACE_S) or (
            zero_t is not None and time.time() - zero_t > 60.0
        )
        if grace_hit:
            why = "sibling failure" if fail_t is not None else "asymmetric rc=0 exit"
            for rank, p, _lp in procs:
                if rank not in done and p.poll() is None:
                    print(f"{MARK} terminating peer rank {rank} (pid={p.pid}) after {why}", flush=True)
                    _killpg_quiet(p.pid)
                    done[rank] = p.wait()
            break
        if len(done) < len(procs):
            time.sleep(0.5)
    return done


def _killpg_quiet(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGTERM)
        time.sleep(0.5)
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


@contextlib.contextmanager
def _sigterm_to_exit():
    """Convert SIGTERM into SystemExit(143) so try/finally tears down worker process groups and private MPS."""
    prev = signal.getsignal(signal.SIGTERM)

    def _on_term(_signum, _frame):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _on_term)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, prev)


def _log_worker_affinity(
    gpu: str, pid: int, aff: tuple[list[int], str] | None, cpu_budget: int, w: int, base_env: dict[str, str]
) -> None:
    from dexengine.rl.launch import cpu_affinity as CA  # noqa: PLC0415

    aff_cpus = aff[0] if aff else None
    _ok, verified = CA.verify_pid_affinity(pid, aff_cpus)
    aff_desc = f"{verified} ({aff[1]})" if aff else "unchanged"
    if CA.rl_threads_enabled(base_env):
        th = CA.rl_worker_threads(cpu_budget, w, gpu_slots_from_env())
        t_desc = f"OMP={th['OMP_NUM_THREADS']}/BLAS={th['OPENBLAS_NUM_THREADS']}/PXR={th['PXR_WORK_THREAD_LIMIT']}"
    else:
        t_desc = "default(opt-out)"
    print(f"{CA.MARK} GPU{gpu} affinity={aff_desc} budget={cpu_budget} threads={t_desc}", flush=True)


def start_mps_workers(launch, root: Path) -> int:
    """Run `launch.mps_workers` synchronized intra-GPU MPS workers to completion and check all logs for overflows."""
    from dexengine.rl.launch import cpu_affinity as CA  # noqa: PLC0415
    from dexengine.rl.launch import process as P  # noqa: PLC0415

    gpu = launch.process_env.get("CUDA_VISIBLE_DEVICES", "")
    if "," in gpu:
        raise RecipeError(f"{MARK} MPS_WORKERS={launch.mps_workers} requires a single GPU, got GPU={gpu!r}")
    w = resolve_auto_workers(launch)
    port = _free_port()
    aff = CA.resolve_gpu_affinity(gpu)
    aff_cpus = aff[0] if aff else None
    cpu_budget = CA.gpu_cpu_budget(gpu, _available_cpus(), affinity_cpus=aff_cpus)
    base_env = P.child_environ(launch, root)
    launcher = P.launcher_args(P.isaaclab_dir(root))
    pipe_dir = log_dir = None
    owned = False
    procs, tmps = [], []
    with contextlib.ExitStack() as stack, _sigterm_to_exit():
        try:
            pipe_dir, log_dir, owned = _start_private_mps(gpu)
            if owned and gpu:
                base_env["CUDA_VISIBLE_DEVICES"] = client_visible_devices(gpu, owned=True, environ={})
            for rank in range(w):
                r_argv = worker_argv(launch.argv, w, rank)
                lp = rank_log(launch.log, rank)
                tmp = Path(f"/tmp/dex_mps_r{rank}_{os.getpid()}_{int(time.time())}")
                tmp.mkdir(parents=True, exist_ok=True)
                tmps.append(tmp)
                env = _worker_env(
                    base_env,
                    workers=w,
                    rank=rank,
                    gpu=gpu,
                    port=port,
                    pipe_dir=pipe_dir,
                    log_dir=log_dir,
                    tmp=tmp,
                    cpu_budget=cpu_budget,
                )
                fh = stack.enter_context(open(lp, "wb"))
                print(f"{MARK} [{time.strftime('%T')}] rank {rank}/{w} GPU{gpu} -> {lp}", flush=True)
                p = subprocess.Popen(
                    [*launcher, *r_argv],
                    cwd=root,
                    env=env,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    preexec_fn=P._child_preexec(os.getpid(), aff_cpus),
                )
                if rank == 0:
                    _log_worker_affinity(gpu, p.pid, aff, cpu_budget, w, base_env)
                procs.append((rank, p, lp))
                if rank + 1 < w:
                    time.sleep(LAUNCH_STAGGER_S)
            rcs = _wait_all(procs)
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            for _rank, p, _lp in procs:
                if p.poll() is None:
                    _killpg_quiet(p.pid)
                    p.wait()
            for tmp in tmps:
                shutil.rmtree(tmp, ignore_errors=True)
            _stop_private_mps(pipe_dir, log_dir, owned)

    rc = rcs.get(0, 1) if all(v == 0 for v in rcs.values()) else next(v for v in rcs.values() if v != 0)
    print(f"  rc={rc} (ranks={rcs})", flush=True)
    verdict = P.overflow_verdict(launch.log, rc)
    for rank in range(1, w):
        v = P.overflow_verdict(rank_log(launch.log, rank), 0)
        if v == P.PHYSX_OVERFLOW_RC:
            verdict = P.PHYSX_OVERFLOW_RC
    return verdict
