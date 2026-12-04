"""GPU-local CPU affinity (NUMA pinning) and per-GPU RL worker thread budgets.

On multi-socket, multi-GPU bare-metal hosts (no per-GPU cgroup), launching several RL trainers concurrently without
CPU pinning or per-GPU thread caps causes cross-NUMA memory traffic and severe thread oversubscription (e.g. 8 GPUs x
4 workers each spawning 8 OMP/MKL + 16 PXR threads on 64 cores).

This module is the single owner of:
- Reading GPU PCIe bus IDs and Linux sysfs ``local_cpulist`` (never caching across hosts, zero external binaries
  beyond ``nvidia-smi`` and stdlib ``os.sched_setaffinity``).
- Partitioning disjoint NUMA-local CPU cores per GPU when ``dexengine.cluster.runner`` schedules ``> 1`` GPUs.
- Automatically pinning standalone bare-metal launches to their GPU's local NUMA socket (strict subset of
  ``os.sched_getaffinity(0)``) while leaving single-NUMA hosts and cgroup/Slurm-isolated pods untouched.
- Sizing per-GPU RL worker CPU budgets and bounding ``OMP`` / ``MKL`` / ``OPENBLAS`` / ``PXR_WORK_THREAD_LIMIT``.

Set ``DEXENGINE_CPU_AFFINITY=0`` to disable ``sched_setaffinity`` explicitly, and ``DEXENGINE_RL_THREADS=0`` to opt out
of RL worker thread-pool caps. GPU indices follow ``nvidia-smi`` PCI bus order (matches ``CUDA_VISIBLE_DEVICES`` under
``CUDA_DEVICE_ORDER=PCI_BUS_ID`` or on homogeneous multi-GPU hosts).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

#: Explicit opt-out for process CPU affinity pinning ("0" / "off" / "false" / "no" disables sched_setaffinity).
AFFINITY_ENV = "DEXENGINE_CPU_AFFINITY"
#: Explicit opt-out for RL worker thread-pool caps ("0" / "off" / "false" / "no" keeps default thread counts).
THREADS_ENV = "DEXENGINE_RL_THREADS"
#: Per-GPU usable CPU budget passed from multi-GPU runners (or caller) to cap RL worker thread pools.
CPU_BUDGET_ENV = "DEXENGINE_GPU_CPUS"
#: Explicit Linux cpulist (e.g. "0-7", "32-39") passed from multi-GPU runners to pin a GPU's workers to disjoint cores.
CPU_LIST_ENV = "DEXENGINE_GPU_CPULIST"
#: Hard cap on per-worker math BLAS/OpenMP threads inside multi-worker RL (GPU executes physics & PPO).
RL_MAX_MATH_THREADS = 2
#: Hard cap on per-worker USD TBB threads inside multi-worker RL (fast boot without multi-GPU TBB oversubscription).
RL_MAX_PXR_THREADS = 8
#: Minimum cores per GPU before hard partitioning activates in multi-GPU runner mode.
MIN_PARTITION_CORES = 2
MARK = "[CPU_AFFINITY]"

_ENABLED = frozenset({"", "1", "on", "true", "yes"})
_DISABLED = frozenset({"0", "off", "false", "no"})


def _parse_bool_env(name: str, environ: dict | None = None) -> bool:
    env = os.environ if environ is None else environ
    val = str(env.get(name, "")).strip().lower()
    if val in _ENABLED:
        return True
    if val in _DISABLED:
        return False
    raise ValueError(f"{MARK} invalid {name}={env.get(name)!r} (expected 1/on/true/yes or 0/off/false/no)")


def affinity_enabled(environ: dict | None = None) -> bool:
    """True unless ``DEXENGINE_CPU_AFFINITY`` explicitly opts out; unknown values raise ``ValueError``."""
    return _parse_bool_env(AFFINITY_ENV, environ)


def rl_threads_enabled(environ: dict | None = None) -> bool:
    """True unless ``DEXENGINE_RL_THREADS`` explicitly opts out; unknown values raise ``ValueError``."""
    return _parse_bool_env(THREADS_ENV, environ)


def parse_cpulist(spec: str) -> set[int]:
    """Parse a Linux cpulist string (e.g. ``'0-7,16-23'``) into a set of CPU indices."""
    out: set[int] = set()
    for part in str(spec or "").strip().split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, _, hi_s = tok.partition("-")
            if lo_s.isdigit() and hi_s.isdigit():
                lo, hi = int(lo_s), int(hi_s)
                if lo <= hi:
                    out.update(range(lo, hi + 1))
        elif tok.isdigit():
            out.add(int(tok))
    return out


def format_cpulist(cpus: set[int] | list[int] | tuple[int, ...]) -> str:
    """Format CPU indices into compact Linux cpulist notation (e.g. ``{0,1,2,8,9} -> '0-2,8-9'``)."""
    ordered = sorted(set(cpus))
    if not ordered:
        return ""
    ranges: list[str] = []
    start = prev = ordered[0]
    for c in ordered[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = c
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def _normalize_bdf(raw: str) -> str:
    """Normalize nvidia-smi 8-hex domain PCI bus ID (``00000000:17:00.0``) to Linux sysfs (``0000:17:00.0``)."""
    s = str(raw or "").strip().lower()
    if s.startswith("00000000:"):
        return "0000:" + s[len("00000000:") :]
    return s


def gpu_pci_bus_ids() -> dict[str, str]:
    """Map physical GPU index string -> normalized sysfs PCI bus ID via ``nvidia-smi`` (empty on failure).

    Indices follow ``nvidia-smi`` PCI bus order (matches ``CUDA_VISIBLE_DEVICES`` under ``CUDA_DEVICE_ORDER=PCI_BUS_ID``
    or on homogeneous multi-GPU hosts).
    """
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError, TypeError):
        return {}
    if r.returncode != 0 or not r.stdout.strip():
        return {}
    out: dict[str, str] = {}
    for ln in r.stdout.splitlines():
        parts = [p.strip() for p in ln.split(",", 1)]
        if len(parts) == 2 and parts[0].isdigit() and parts[1]:
            out[parts[0]] = _normalize_bdf(parts[1])
    return out


def gpu_local_cpus(
    gpu: str,
    *,
    bus_ids: dict[str, str] | None = None,
    sysfs_pci: Path = Path("/sys/bus/pci/devices"),
) -> set[int]:
    """Read Linux sysfs ``local_cpulist`` for physical GPU index ``gpu`` (empty set if unavailable)."""
    g = str(gpu or "").strip()
    if not g or "," in g:
        return set()
    ids = gpu_pci_bus_ids() if bus_ids is None else bus_ids
    bdf = ids.get(g)
    if not bdf:
        return set()
    try:
        return parse_cpulist((sysfs_pci / bdf / "local_cpulist").read_text())
    except OSError:
        return set()


def _allowed_cpus() -> set[int]:
    try:
        return set(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return set()


def is_cgroup_cpu_limited(
    *,
    environ: dict | None = None,
    cpu_limit_fn=None,
    allowed: set[int] | None = None,
    total_cpus: int | None = None,
) -> bool:
    """True when this process is already CPU-isolated by Slurm, a cgroup CPU quota, or a restricted cpuset."""
    env = os.environ if environ is None else environ
    if any(env.get(k) for k in ("SLURM_JOB_ID", "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE")):
        return True
    allow = _allowed_cpus() if allowed is None else set(allowed)
    tot = (os.cpu_count() or 0) if total_cpus is None else int(total_cpus)
    if allow and tot > 0 and len(allow) < tot:
        return True
    if cpu_limit_fn is None:
        from dexengine.core import capacity as C  # noqa: PLC0415

        cpu_limit_fn = C.cpu_limit
    try:
        _, src = cpu_limit_fn()
    except Exception:  # noqa: BLE001
        return False
    return src in ("cpu.max", "cpu.v1")


def _is_heterogeneous_cpus(
    cores: tuple[int, ...] | list[int] | set[int],
    *,
    sysfs_cpu: Path = Path("/sys/devices/system/cpu"),
    cpu_freqs: dict[int, int] | None = None,
) -> bool:
    """True when ``cores`` have distinct ``cpuinfo_max_freq`` values (e.g. hybrid P+E core desktop CPUs)."""
    vals: set[int] = set()
    for c in cores:
        if cpu_freqs is not None:
            if c in cpu_freqs:
                vals.add(int(cpu_freqs[c]))
            continue
        try:
            raw = (sysfs_cpu / f"cpu{c}" / "cpufreq" / "cpuinfo_max_freq").read_text().strip()
            if raw.isdigit():
                vals.add(int(raw))
        except OSError:
            continue
    return len(vals) > 1


def partition_gpu_cpus(
    gpus: list[str],
    *,
    allowed: set[int] | None = None,
    local_by_gpu: dict[str, set[int]] | None = None,
    environ: dict | None = None,
    cpu_freqs: dict[int, int] | None = None,
    cgroup_limited: bool | None = None,
) -> dict[str, str]:
    """Partition allowed CPUs into disjoint NUMA-local cpulists when managing ``len(gpus) > 1`` GPUs on bare metal.

    Skips partitioning for single-GPU runs, cgroup/Slurm-isolated pods, explicit opt-out, or insufficient cores. On
    homogeneous NUMA sockets, slices across all host GPUs sharing each socket so concurrent runners on disjoint GPUs
    never overlap cores. On hybrid P+E core groups (distinct ``cpuinfo_max_freq``), skips asymmetric sub-slicing.
    """
    uniq = list(dict.fromkeys(str(g).strip() for g in gpus if str(g).strip()))
    if len(uniq) <= 1 or not affinity_enabled(environ):
        return {}
    allow = _allowed_cpus() if allowed is None else set(allowed)
    if not allow:
        return {}
    limited = is_cgroup_cpu_limited(environ=environ, allowed=allow) if cgroup_limited is None else cgroup_limited
    if limited:
        return {}
    if local_by_gpu is None:
        ids = gpu_pci_bus_ids()
        all_g = list(dict.fromkeys([*ids.keys(), *uniq]))
        local_by_gpu = {g: gpu_local_cpus(g, bus_ids=ids) for g in all_g}
    peer_gpus = sorted(set(local_by_gpu) | set(uniq), key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
    groups: dict[tuple[int, ...], list[str]] = {}
    for g in peer_gpus:
        eff = (local_by_gpu.get(g) or set()) & allow
        key = tuple(sorted(eff if eff else allow))
        groups.setdefault(key, []).append(g)
    wanted = set(uniq)
    out: dict[str, str] = {}
    for cores, grp_gpus in groups.items():
        if _is_heterogeneous_cpus(cores, cpu_freqs=cpu_freqs):
            if len(cores) < len(allow):
                cl = format_cpulist(cores)
                for g in grp_gpus:
                    if g in wanted:
                        out[g] = cl
            continue
        n = len(grp_gpus)
        if len(cores) < n * MIN_PARTITION_CORES:
            continue
        base, rem = divmod(len(cores), n)
        idx = 0
        for i, g in enumerate(grp_gpus):
            take = base + (1 if i < rem else 0)
            if g in wanted:
                out[g] = format_cpulist(cores[idx : idx + take])
            idx += take
    return out


def resolve_gpu_affinity(
    gpu: str,
    *,
    environ: dict | None = None,
    allowed: set[int] | None = None,
    local_cpus: set[int] | None = None,
    cgroup_limited: bool | None = None,
) -> tuple[list[int], str] | None:
    """Resolve ``(sorted_cpus, source)`` to pin a single-GPU trainer process to, or ``None`` for no pinning.

    Always intersects with ``os.sched_getaffinity(0)`` so a process can never request cores outside its cgroup cpuset.
    """
    env = os.environ if environ is None else environ
    g = str(gpu or "").strip()
    if not g or "," in g or not affinity_enabled(env):
        return None
    allow = _allowed_cpus() if allowed is None else set(allowed)
    if not allow:
        return None
    explicit = str(env.get(CPU_LIST_ENV, "")).strip()
    if explicit:
        inter = sorted(parse_cpulist(explicit) & allow)
        return (inter, "env") if inter else None
    limited = is_cgroup_cpu_limited(environ=env, allowed=allow) if cgroup_limited is None else cgroup_limited
    if limited:
        return None
    local = gpu_local_cpus(g) if local_cpus is None else set(local_cpus)
    inter = sorted(local & allow)
    if inter and len(inter) < len(allow):
        return (inter, "numa")
    return None


def gpu_cpu_budget(
    gpu: str,
    available_cpus: int,
    *,
    environ: dict | None = None,
    bus_ids: dict[str, str] | None = None,
    local_cpus_fn=None,
    cgroup_limited: bool | None = None,
    affinity_cpus: list[int] | None = None,
) -> int:
    """Effective CPU budget for one GPU's RL workers so bare-metal multi-GPU hosts do not oversubscribe threads."""
    env = os.environ if environ is None else environ
    avail = max(1, int(available_cpus))
    raw_budget = str(env.get(CPU_BUDGET_ENV, "")).strip()
    if raw_budget.isdigit() and int(raw_budget) >= 1:
        return max(1, min(int(raw_budget), avail))
    if str(env.get(CPU_LIST_ENV, "")).strip() and affinity_cpus:
        return max(1, min(len(affinity_cpus), avail))
    limited = is_cgroup_cpu_limited(environ=env) if cgroup_limited is None else cgroup_limited
    if limited:
        return avail
    g = str(gpu or "").strip()
    if not g or "," in g:
        return avail
    ids = gpu_pci_bus_ids() if bus_ids is None else bus_ids
    if len(ids) <= 1 or g not in ids:
        return avail
    read_local = (lambda gid: gpu_local_cpus(gid, bus_ids=ids)) if local_cpus_fn is None else local_cpus_fn
    my_local = read_local(g)
    if my_local:
        peers = sum(1 for gid in ids if read_local(gid) == my_local)
        pool = min(len(my_local), avail)
        return max(1, pool // max(1, peers))
    return max(1, avail // len(ids))


def rl_worker_threads(cpu_budget: int, workers: int, slots: int = 1) -> dict[str, str]:
    """Bounded per-worker thread counts (OMP/MKL/OPENBLAS <= 2, PXR <= 8) for multi-worker RL."""
    cores = max(1, int(cpu_budget) // max(1, int(workers) * max(1, int(slots))))
    math_t = str(max(1, min(RL_MAX_MATH_THREADS, cores // 2)))
    blas_t = str(max(1, min(RL_MAX_MATH_THREADS, cores)))
    pxr_t = str(max(1, min(RL_MAX_PXR_THREADS, cores)))
    return {
        "OMP_NUM_THREADS": math_t,
        "MKL_NUM_THREADS": math_t,
        "OPENBLAS_NUM_THREADS": blas_t,
        "PXR_WORK_THREAD_LIMIT": pxr_t,
    }


def apply_affinity(cpus: list[int] | None) -> bool:
    """Bind the current process to ``cpus`` via ``os.sched_setaffinity``; warns to stderr on failure."""
    if not cpus:
        return False
    if not hasattr(os, "sched_setaffinity"):
        return False
    try:
        os.sched_setaffinity(0, set(cpus))
        return True
    except OSError as exc:
        sys.stderr.write(f"{MARK} WARN sched_setaffinity({format_cpulist(cpus)}) failed: {exc}\n")
        sys.stderr.flush()
        return False


def verify_pid_affinity(pid: int, requested: list[int] | None) -> tuple[bool, str]:
    """Read live kernel CPU affinity of ``pid`` after spawn so log markers report applied state, not only intent."""
    if not requested:
        return True, "unchanged"
    if not hasattr(os, "sched_getaffinity"):
        return False, f"unverified({format_cpulist(requested)})"
    try:
        actual = sorted(os.sched_getaffinity(int(pid)))
    except (OSError, TypeError, ValueError):
        return False, f"unverified({format_cpulist(requested)})"
    if set(actual) == set(requested):
        return True, f"{format_cpulist(actual)} ({len(actual)} cores)"
    return False, f"mismatch(actual={format_cpulist(actual)}, requested={format_cpulist(requested)})"
