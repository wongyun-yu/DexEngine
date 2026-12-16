"""Stage 4 queues, leases and preflight checks. Load the CLI modules only when their public API is used."""

from importlib import import_module

_EXPORTS = {
    "decoupled": (
        "CPU_ONLY_STAGES",
        "cpu_env_defaults",
        "gpu_env_defaults",
        "run_cpu_worker",
        "run_gpu_worker",
    ),
    "stage_queue": ("LeaseHeartbeat", "StageQueue", "bundle_group_key"),
    "gate": (
        "HEAVY_RAM_STAGES",
        "GateConfig",
        "GpuSnapshot",
        "MemSnapshot",
        "ResourceGate",
    ),
    "claims": (
        "ClaimLease",
        "active_lease_bundles",
        "prune_orphan_scratch",
        "reconcile_stale_claims",
    ),
    "preflight": (
        "CheckResult",
        "run_preflight",
        "stage4_eligible_clips",
        "write_f0_clip_list",
    ),
    "watchdog": (
        "ProgressWatchdog",
        "StallAlert",
        "WatchdogConfig",
        "check_queue_health",
    ),
}
_MODULE = {symbol: module for module, names in _EXPORTS.items() for symbol in names}
__all__ = sorted(_MODULE)


def __getattr__(name):
    if name not in _MODULE:
        raise AttributeError(name)
    value = getattr(import_module(f".{_MODULE[name]}", __name__), name)
    globals()[name] = value
    return value
