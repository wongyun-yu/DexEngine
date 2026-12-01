"""Distributed PPO support for Intra-GPU CUDA MPS split-and-merge (`DEXENGINE_INTRA_GPU_MPS=1`) and cross-rank
RunningStandardScaler synchronization.

When multiple PPO ranks share one physical GPU under CUDA MPS (`LOCAL_RANK=0` on all ranks, `WORLD_SIZE > 1`):
  1. `configure_before_skrl()` routes skrl's `init_process_group("nccl", ...)` to `"gloo"` (NCCL rejects two ranks on
     one GPU by default; gloo runs direct CUDA all_reduce across same-GPU ranks in ~0.5 ms/minibatch).
  2. `install_scaler_sync()` synchronizes skrl's `RunningStandardScaler._compute(..., train=True)` across ranks via
     exact float64 parallel mean/variance (one all_reduce per call), matching single-process global batch statistics
     and keeping `running_mean`, `running_variance` and `current_count` identical across all ranks.
  3. `reduce_models(policy, value)` fuses policy + value gradient all-reduces into a single collective per minibatch.
  4. `sync_stop_flag(stop, device)` broadcasts rank-0 early-stop / planned-restart decisions so ranks exit in lockstep.
"""

from __future__ import annotations

from contextlib import contextmanager
import os

INTRA_GPU_MPS_ENV = "DEXENGINE_INTRA_GPU_MPS"
MARK = "[INTRA_GPU_MPS]"

_LOCAL_SCALER_ONLY = False
_IPC_BRIDGES: list = []


@contextmanager
def local_scaler_updates():
    """Temporarily keep RunningStandardScaler updates local (used during Rank-0 merged MPS PPO updates)."""
    global _LOCAL_SCALER_ONLY
    prev = _LOCAL_SCALER_ONLY
    _LOCAL_SCALER_ONLY = True
    try:
        yield
    finally:
        _LOCAL_SCALER_ONLY = prev


def register_ipc_bridge(bridge) -> None:
    """Register an active CUDA IPC bridge so ``destroy_if_initialized`` releases remote handles cleanly."""
    _IPC_BRIDGES.append(bridge)


def configure_before_skrl() -> None:
    """Route `torch.distributed.init_process_group("nccl", ...)` to `"gloo"` for same-GPU MPS runs.

    Must run BEFORE `import skrl` because `skrl/__init__.py` initializes the process group at import time.
    """
    if os.environ.get(INTRA_GPU_MPS_ENV) != "1" or int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        return
    import torch.distributed as dist  # noqa: PLC0415

    if getattr(dist.init_process_group, "_dex_mps_patched", False):
        return
    orig_init = dist.init_process_group

    def _wrapped_init(backend=None, *args, **kwargs):
        if backend == "nccl" or (backend is None and kwargs.get("backend") == "nccl"):
            print(f"{MARK} routing torch.distributed backend nccl -> gloo (same-GPU MPS)", flush=True)
            backend = "gloo"
            if "backend" in kwargs:
                kwargs["backend"] = "gloo"
        return orig_init(backend, *args, **kwargs)

    _wrapped_init._dex_mps_patched = True
    dist.init_process_group = _wrapped_init


def parallel_moments(x, world_size: int):
    """Exact float64 global `(mean, unbiased_var, total_count)` across equal-sized ranks via one all_reduce."""
    import torch  # noqa: PLC0415
    import torch.distributed as dist  # noqa: PLC0415

    dims = (0, 1) if x.dim() == 3 else (0,)
    n = x.shape[0] * x.shape[1] if x.dim() == 3 else x.shape[0]
    xf = x.to(dtype=torch.float64)
    m = xf.mean(dim=dims)
    v = xf.var(dim=dims, unbiased=False)
    packed = torch.stack([m, v + m * m], dim=0).contiguous()
    dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    packed /= float(world_size)
    g_mean = packed[0]
    g_var_pop = torch.clamp(packed[1] - g_mean * g_mean, min=0.0)
    tot_n = world_size * n
    g_var = g_var_pop * (tot_n / max(tot_n - 1, 1))
    return g_mean, g_var, tot_n


def install_scaler_sync() -> None:
    """Install exact cross-rank synchronization on skrl's `RunningStandardScaler` when distributed."""
    from skrl import config as skrl_cfg  # noqa: PLC0415

    if not skrl_cfg.torch.is_distributed:
        return
    import torch.distributed as dist  # noqa: PLC0415
    from skrl.resources.preprocessors.torch import RunningStandardScaler  # noqa: PLC0415

    if getattr(RunningStandardScaler._compute, "_dex_sync_patched", False):
        return
    orig_compute = RunningStandardScaler._compute

    def _synced_compute(self, x, train=False, inverse=False):
        if train and not _LOCAL_SCALER_ONLY and skrl_cfg.torch.is_distributed and dist.is_initialized():
            g_mean, g_var, tot_n = parallel_moments(x, skrl_cfg.torch.world_size)
            self._parallel_variance(g_mean, g_var, tot_n)
            return orig_compute(self, x, train=False, inverse=inverse)
        return orig_compute(self, x, train=train, inverse=inverse)

    _synced_compute._dex_sync_patched = True
    RunningStandardScaler._compute = _synced_compute
    print(f"{MARK} RunningStandardScaler cross-rank Welford sync installed", flush=True)


def reduce_models(policy, value) -> None:
    """Average gradients of `policy` (and distinct `value`) across ranks in one fused all_reduce."""
    import torch  # noqa: PLC0415
    import torch.distributed as dist  # noqa: PLC0415
    from skrl import config as skrl_cfg  # noqa: PLC0415

    models = (policy,) if policy is value else (policy, value)
    params = [p for m in models for p in m.parameters() if p.grad is not None]
    if not params:
        return
    flat = torch.cat([p.grad.view(-1) for p in params])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat /= float(skrl_cfg.torch.world_size)
    offset = 0
    for p in params:
        n = p.numel()
        p.grad.data.copy_(flat[offset : offset + n].view_as(p.grad.data))
        offset += n


def sync_stop_flag(stop: bool, device) -> bool:
    """All-reduce a boolean stop flag (logical OR) across distributed ranks so every rank exits together."""
    import torch  # noqa: PLC0415
    import torch.distributed as dist  # noqa: PLC0415
    from skrl import config as skrl_cfg  # noqa: PLC0415

    if not (skrl_cfg.torch.is_distributed and dist.is_initialized()):
        return bool(stop)
    flag = torch.tensor([1 if stop else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def destroy_if_initialized() -> None:
    """Release any active CUDA IPC bridges and cleanly tear down the torch.distributed process group."""
    import torch.distributed as dist  # noqa: PLC0415

    if _IPC_BRIDGES:
        for bridge in list(_IPC_BRIDGES):
            bridge.close()
        _IPC_BRIDGES.clear()
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
