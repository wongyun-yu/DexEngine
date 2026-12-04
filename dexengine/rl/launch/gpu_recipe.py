"""Per-VRAM-tier Stage 3 RL GPU recipe resolver for ``single`` latency vs ``throughput`` multi-bundle campaigns.

Computes Stage 3 RL concurrency and environment defaults purely from live hardware budgets (total/free GPU VRAM,
host RAM, and usable vCPUs) with zero GPU-model-name branching, reading every underlying default from its single owner:

- Concurrency (``slots x workers``, ``GPU_MODE_ENV``, ``SLOTS_ENV``): ``dexengine.rl.launch.mps``
- Memory-hardening defaults (``RL_MEMORY_ENV_DEFAULTS``): ``dexengine.rl.launch.process``
- Arm-plant kernel backend default (``arm_plant_backend``): ``dexengine.rl.tasks.switches``

Consumed directly by ``dexengine.cluster.runner._slot_env`` and available via CLI inspection:
``python3 -m dexengine.rl.launch.gpu_recipe [--gpu 0] [--mode single|throughput] [--table]``
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys

from dexengine.rl.launch import mps, process
from dexengine.rl.tasks import switches

#: Reference VRAM tiers (label, total_mib, typical host RAM GiB, typical vCPUs) for ``--table``.
REFERENCE_TIERS = (
    ("24 GiB", 24576, 64.0, 12),
    ("32 GiB", 32607, 64.0, 16),
    ("48 GiB", 46068, 90.0, 12),
    ("80 GiB", 81920, 128.0, 24),
    ("96 GiB", 98304, 160.0, 24),
)


@dataclasses.dataclass(frozen=True)
class GpuRecipe:
    """Resolved Stage 3 RL per-GPU recipe for one scheduling mode (``single`` or ``throughput``)."""

    mode: str
    total_mib: int
    free_mib: int
    rl_slots: int
    rl_workers: int
    rl_per_slot_mib: int
    arm_plant_backend: str
    memory_env: dict[str, str]

    def rl_env(self) -> dict[str, str]:
        """Environment variables applying the Stage 3 RL recipe (mode, slots, backend, memory defaults)."""
        return {
            **rl_slot_env(self.mode, self.rl_slots),
            switches.ENV_NAME["arm_plant_backend"]: self.arm_plant_backend,
            **self.memory_env,
        }


def rl_slot_env(gpu_mode: str, slots: int) -> dict[str, str]:
    """Per-slot RL environment shared by ``dexengine.cluster.runner._slot_env`` and ``GpuRecipe.rl_env``."""
    if slots <= 1:
        return {mps.GPU_MODE_ENV: "single", mps.SLOTS_ENV: "1"} if gpu_mode == "single" else {}
    return {
        mps.GPU_MODE_ENV: gpu_mode,
        mps.SLOTS_ENV: str(slots),
        "TORCHINDUCTOR_COMPILE_THREADS": process.RL_MEMORY_ENV_DEFAULTS["TORCHINDUCTOR_COMPILE_THREADS"],
    }


def plan_gpu_recipe(
    total_mib: int,
    free_mib: int | None = None,
    *,
    mode: str | None = None,
    host_ram_gib: float | None = None,
    usable_cpus: int | None = None,
    ne: int = 4096,
) -> GpuRecipe:
    """Resolve the Stage 3 RL ``GpuRecipe`` from live GPU VRAM, host RAM, usable vCPUs, and ``mode``."""
    resolved_mode = mps.default_gpu_mode() if mode is None else mode
    conc = mps.plan_gpu_concurrency(
        total_mib, free_mib, mode=resolved_mode, host_ram_gib=host_ram_gib, usable_cpus=usable_cpus, ne=ne
    )
    backend = (
        os.environ.get(switches.ENV_NAME["arm_plant_backend"], "").strip().lower()
        or switches.ARM_PLANT_CUDA_DEFAULT_BACKEND
    )
    return GpuRecipe(
        mode=conc.mode,
        total_mib=conc.total_mib,
        free_mib=conc.free_mib,
        rl_slots=conc.slots,
        rl_workers=conc.workers,
        rl_per_slot_mib=conc.per_slot_mib,
        arm_plant_backend=backend,
        memory_env=dict(process.RL_MEMORY_ENV_DEFAULTS),
    )


def detect_gpu_recipe(
    gpu: str = "0",
    *,
    mode: str | None = None,
    host_ram_gib: float | None = None,
    usable_cpus: int | None = None,
    ne: int = 4096,
) -> GpuRecipe | None:
    """Query live GPU VRAM via nvidia-smi and return ``GpuRecipe`` (None if nvidia-smi is unavailable)."""
    vram = mps._gpu_vram_mib(gpu)
    if vram is None:
        return None
    cpus = mps._available_cpus() if usable_cpus is None else usable_cpus
    return plan_gpu_recipe(vram[0], vram[1], mode=mode, host_ram_gib=host_ram_gib, usable_cpus=cpus, ne=ne)


def format_recipe_table() -> str:
    """Render the reference VRAM-tier Stage 3 RL table comparing ``single`` vs ``throughput``."""
    hdr = f"{'VRAM Tier':<9} | {'Mode':<10} | {'Stage 3 RL':<11} | {'Per-Slot MiB':<12} | {'RL Defaults'}"
    sep = "-" * len(hdr)
    lines = [hdr, sep]
    for label, vram_mib, ram_gib, cpus in REFERENCE_TIERS:
        for mode in ("single", "throughput"):
            r = plan_gpu_recipe(vram_mib, mode=mode, host_ram_gib=ram_gib, usable_cpus=cpus)
            s3 = f"{r.rl_slots}xW={r.rl_workers}"
            ind = r.memory_env["TORCHINDUCTOR_COMPILE_THREADS"]
            arena = r.memory_env["MALLOC_ARENA_MAX"]
            stack = f"plant={r.arm_plant_backend}, ind={ind}, arena={arena}"
            lines.append(f"{label:<9} | {mode:<10} | {s3:<11} | {r.rl_per_slot_mib:<12} | {stack}")
    return "\n".join(lines)


def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Inspect per-VRAM-tier Stage 3 RL recipes (single vs throughput).")
    p.add_argument("--gpu", default="0", help="GPU index to query via nvidia-smi (default: 0)")
    p.add_argument("--mode", choices=mps.GPU_MODES, default=mps.default_gpu_mode(), help="single | throughput")
    p.add_argument("--vram-mib", type=int, default=None, help="Explicit GPU VRAM in MiB (skips nvidia-smi)")
    p.add_argument("--ram-gib", type=float, default=None, help="Host RAM budget per GPU in GiB")
    p.add_argument("--cpus", type=int, default=None, help="Usable vCPUs per GPU")
    p.add_argument("--ne", type=int, default=4096, help="Total RL environments (default: 4096)")
    p.add_argument("--table", action="store_true", help="Print the reference 24–96 GiB single vs throughput table")
    args = p.parse_args(argv)
    if args.table:
        print(format_recipe_table())
        return 0
    if args.vram_mib is not None:
        r = plan_gpu_recipe(args.vram_mib, mode=args.mode, host_ram_gib=args.ram_gib, usable_cpus=args.cpus, ne=args.ne)
    else:
        r = detect_gpu_recipe(args.gpu, mode=args.mode, host_ram_gib=args.ram_gib, usable_cpus=args.cpus, ne=args.ne)
        if r is None:
            msg = f"{mps.MARK} unable to query GPU {args.gpu} via nvidia-smi (pass --vram-mib or --table)"
            print(msg, file=sys.stderr)
            return 1
    ind = r.memory_env["TORCHINDUCTOR_COMPILE_THREADS"]
    print(
        f"[GPU_RECIPE] mode={r.mode} vram={r.free_mib}/{r.total_mib}MiB "
        f"stage3_rl={r.rl_slots}xW={r.rl_workers}({r.rl_per_slot_mib}MiB/slot) "
        f"arm_plant_backend={r.arm_plant_backend} compile_threads={ind}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
