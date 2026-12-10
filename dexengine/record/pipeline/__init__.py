"""Stage-4 production pipeline orchestration, resource gates, ClaimLease, watchdog, and preflight (v0.6)."""

from dexengine.record.pipeline.decoupled import (
    CPU_ONLY_STAGES,
    LeaseHeartbeat,
    StageQueue,
    bundle_group_key,
    cpu_env_defaults,
    gpu_env_defaults,
    run_cpu_worker,
    run_gpu_worker,
)
from dexengine.record.pipeline.gate import (
    HEAVY_RAM_STAGES,
    ClaimLease,
    GateConfig,
    GpuSnapshot,
    MemSnapshot,
    ResourceGate,
    active_lease_bundles,
    prune_orphan_scratch,
    reconcile_stale_claims,
)
from dexengine.record.pipeline.preflight import (
    CheckResult,
    run_preflight,
    stage4_eligible_clips,
    write_f0_clip_list,
)
from dexengine.record.pipeline.watchdog import ProgressWatchdog, StallAlert, WatchdogConfig, check_queue_health

__all__ = [
    "CPU_ONLY_STAGES",
    "HEAVY_RAM_STAGES",
    "CheckResult",
    "ClaimLease",
    "GateConfig",
    "GpuSnapshot",
    "LeaseHeartbeat",
    "MemSnapshot",
    "ProgressWatchdog",
    "ResourceGate",
    "StageQueue",
    "StallAlert",
    "WatchdogConfig",
    "active_lease_bundles",
    "bundle_group_key",
    "check_queue_health",
    "cpu_env_defaults",
    "gpu_env_defaults",
    "prune_orphan_scratch",
    "reconcile_stale_claims",
    "run_cpu_worker",
    "run_gpu_worker",
    "run_preflight",
    "stage4_eligible_clips",
    "write_f0_clip_list",
]
