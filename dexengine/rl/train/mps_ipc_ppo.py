"""Zero-copy same-GPU CUDA IPC bridge for Rank-0 merged PPO updates under CUDA MPS.

When ``DEXENGINE_INTRA_GPU_MPS=1`` runs ``W`` workers on ONE physical GPU, running ``W`` concurrent distributed PPO
updates contends on GPU SMs/L2 and performs ~178 CPU-bounced gloo ``all_reduce`` collectives per iteration. Because all
ranks live on the same GPU, Rank 0 allocates one shared ``(T, W*N, D)`` rollout buffer per tensor and maps each
worker's ``memory.tensors[k]`` directly onto its slice ``shared[k][:, r*N:(r+1)*N]`` via CUDA IPC. Rollout writes land
in place with zero ``torch.cat`` copies, Rank 0 runs ONE single-process PPO update on the full ``(T, W*N)`` batch, and
updated weights + scalers broadcast back via a single barrier + fused ``torch._foreach_copy_``.
"""

from __future__ import annotations

import gc
import os

import torch
import torch.distributed as dist

RANK0_PPO_ENV = "DEXENGINE_MPS_RANK0_PPO"
MARK = "[MPS_IPC_PPO]"


def enabled(device) -> bool:
    """True when intra-GPU CUDA MPS Rank-0 merged PPO should be used."""
    from skrl import config as skrl_cfg  # noqa: PLC0415

    from dexengine.rl.train.dist_mps import INTRA_GPU_MPS_ENV  # noqa: PLC0415

    if os.environ.get(INTRA_GPU_MPS_ENV) != "1" or os.environ.get(RANK0_PPO_ENV, "1") == "0":
        return False
    if not (skrl_cfg.torch.is_distributed and dist.is_initialized() and skrl_cfg.torch.world_size > 1):
        return False
    return torch.device(device).type == "cuda"


def sample_merged_minibatches(merged: dict[str, torch.Tensor], names: list[str], mini_batches: int) -> list[tuple]:
    """Zero-copy contiguous mini-batching over merged ``(T, W*N, D)`` tensors (matches skrl RandomMemory.sample_all)."""
    first = merged[names[0]]
    total = first.shape[0] * first.shape[1]
    if mini_batches <= 1:
        return [tuple(merged[k].reshape(total, -1) for k in names)]
    batch_size = total // mini_batches
    flat = [merged[k].reshape(total, -1) for k in names]
    return [tuple(t[batch_size * i : batch_size * (i + 1)] for t in flat) for i in range(mini_batches)]


def _collect_module_tensors(objs) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Collect unique floating-point parameters and buffers of ``objs`` split by (f32, f64)."""
    seen: set[int] = set()
    f32: list[torch.Tensor] = []
    f64: list[torch.Tensor] = []
    for obj in objs:
        if not isinstance(obj, torch.nn.Module):
            continue
        for t in (*obj.parameters(), *obj.buffers()):
            if id(t) in seen or not t.is_floating_point():
                continue
            seen.add(id(t))
            if t.dtype == torch.float64:
                f64.append(t)
            elif t.dtype == torch.float32:
                f32.append(t)
            else:
                raise RuntimeError(f"{MARK} unsupported sync tensor dtype {t.dtype}")
    return f32, f64


def _build_slices(tensors: list[torch.Tensor], buf: torch.Tensor, start: int = 0) -> tuple[list[torch.Tensor], int]:
    views: list[torch.Tensor] = []
    off = start
    for t in tensors:
        n = t.numel()
        views.append(buf[off : off + n].view(t.shape))
        off += n
    return views, off


def _foreach_copy(dsts: list[torch.Tensor], srcs: list[torch.Tensor]) -> None:
    if dsts:
        with torch.no_grad():
            torch._foreach_copy_(dsts, srcs)


class MPSRank0Bridge:
    """Persistent zero-copy CUDA IPC bridge between intra-GPU MPS rollout workers and rank 0's PPO updater."""

    def __init__(self, agent, tensor_names: tuple[str, ...]) -> None:
        from dexengine.rl.train import dist_mps  # noqa: PLC0415

        self._agent = agent
        self._rank = dist.get_rank()
        self._ws = dist.get_world_size()
        self._device = torch.device(agent.device)
        self._tensor_names = tuple(tensor_names)
        self._closed = False
        self._shared: dict[str, torch.Tensor] = {}

        self._init_shared_rollout(agent)
        n32, n64 = self._init_weight_sync(agent)
        dist_mps.register_ipc_bridge(self)
        if self._rank == 0:
            mb = sum(t.numel() * t.element_size() for t in self._shared.values()) / (1024 * 1024)
            print(
                f"{MARK} Rank-0 merged PPO active (world_size={self._ws}, zero-copy IPC={mb:.1f} MiB, "
                f"sync_f32={n32}, sync_f64={n64})",
                flush=True,
            )

    def _init_shared_rollout(self, agent) -> None:
        """Allocate single ``(T, W*N, D)`` rollout buffers on rank 0 and bind each worker's memory slice in place."""
        from torch.multiprocessing.reductions import reduce_tensor  # noqa: PLC0415

        specs = {k: (tuple(agent.memory.tensors[k].shape), agent.memory.tensors[k].dtype) for k in self._tensor_names}
        t_len, n_local = specs[self._tensor_names[0]][0][:2]
        obs_dim = specs["states"][0][2]
        if self._rank == 0:
            for k, (sh, dt) in specs.items():
                self._shared[k] = torch.empty((sh[0], self._ws * sh[1], *sh[2:]), dtype=dt, device=self._device)
            self._shared["__next_states__"] = torch.empty(
                (self._ws * n_local, obs_dim), dtype=torch.float32, device=self._device
            )
            torch.cuda.synchronize()
            handles = [{k: reduce_tensor(t) for k, t in self._shared.items()}]
        else:
            handles = [None]
        dist.broadcast_object_list(handles, src=0)
        if self._rank > 0:
            self._shared = {k: h[0](*h[1]) for k, h in handles[0].items()}

        sl = slice(self._rank * n_local, (self._rank + 1) * n_local)
        for k in self._tensor_names:
            agent.memory.tensors[k] = self._shared[k][:, sl]
            agent.memory.tensors_view.pop(k, None)
            if hasattr(agent.memory, f"_tensor_{k}"):
                delattr(agent.memory, f"_tensor_{k}")
        self._my_next_states = self._shared["__next_states__"][sl]
        self._shared_rollout = {k: self._shared[k] for k in self._tensor_names}
        gc.collect()
        if self._device.type == "cuda":
            torch.cuda.empty_cache()

    def _init_weight_sync(self, agent) -> tuple[int, int]:
        """Allocate flat CUDA IPC weight/scaler buffers and cache static model views for ``_foreach_copy_``."""
        from torch.multiprocessing.reductions import reduce_tensor  # noqa: PLC0415

        self._model_f32, self._model_f64 = _collect_module_tensors((agent.policy, agent.value))
        sc_f32, sc_f64 = _collect_module_tensors((agent._state_preprocessor, agent._value_preprocessor))
        n32 = sum(t.numel() for t in (*self._model_f32, *sc_f32))
        n64 = sum(t.numel() for t in (*self._model_f64, *sc_f64))
        counts = [None] * self._ws
        dist.all_gather_object(counts, (n32, n64))
        if len(set(counts)) != 1:
            raise RuntimeError(f"{MARK} rank sync-tensor size mismatch: {counts}")

        self._buf_f32 = torch.empty(max(n32, 1), dtype=torch.float32, device=self._device) if self._rank == 0 else None
        self._buf_f64 = torch.empty(max(n64, 1), dtype=torch.float64, device=self._device) if self._rank == 0 else None
        if self._rank == 0:
            torch.cuda.synchronize()
        w_handles = [(reduce_tensor(self._buf_f32), reduce_tensor(self._buf_f64)) if self._rank == 0 else None]
        dist.broadcast_object_list(w_handles, src=0)
        if self._rank > 0:
            h32, h64 = w_handles[0]
            self._buf_f32 = h32[0](*h32[1])
            self._buf_f64 = h64[0](*h64[1])

        self._model_views_f32, self._sc_off_f32 = _build_slices(self._model_f32, self._buf_f32, 0)
        self._model_views_f64, self._sc_off_f64 = _build_slices(self._model_f64, self._buf_f64, 0)
        return n32, n64

    @property
    def is_rank0(self) -> bool:
        return self._rank == 0

    def gather_and_merge(self, next_states: torch.Tensor) -> tuple[dict[str, torch.Tensor] | None, torch.Tensor | None]:
        """Copy terminal ``next_states`` into IPC slice, barrier, and return zero-copy merged buffers on rank 0."""
        self._my_next_states.copy_(next_states)
        torch.cuda.synchronize()
        dist.barrier()
        if self._rank != 0:
            return None, None
        return dict(self._shared_rollout), self._shared["__next_states__"]

    def broadcast_weights(self) -> None:
        """Copy rank-0 parameters & scaler buffers into all workers via 1 barrier + fused ``_foreach_copy_``.

        No trailing sync/barrier is required: workers unpack on their default CUDA stream (ordered before the next
        rollout forward), and rank 0 does not overwrite ``_buf_f32/_buf_f64`` until after the next iteration's
        ``gather_and_merge`` ``cuda.synchronize()`` + ``dist.barrier()``.
        """
        # Re-collect scaler buffers every sync because skrl's RunningStandardScaler rebinds running_mean/var/count.
        sc_f32, sc_f64 = _collect_module_tensors((self._agent._state_preprocessor, self._agent._value_preprocessor))
        sc_views_f32, _ = _build_slices(sc_f32, self._buf_f32, self._sc_off_f32)
        sc_views_f64, _ = _build_slices(sc_f64, self._buf_f64, self._sc_off_f64)
        if self._rank == 0:
            _foreach_copy(self._model_views_f32, self._model_f32)
            _foreach_copy(self._model_views_f64, self._model_f64)
            _foreach_copy(sc_views_f32, sc_f32)
            _foreach_copy(sc_views_f64, sc_f64)
            torch.cuda.synchronize()
        dist.barrier()
        if self._rank > 0:
            _foreach_copy(self._model_f32, self._model_views_f32)
            _foreach_copy(self._model_f64, self._model_views_f64)
            _foreach_copy(sc_f32, sc_views_f32)
            _foreach_copy(sc_f64, sc_views_f64)

    def close(self) -> None:
        """Release remote CUDA IPC references cleanly before process-group teardown."""
        if self._closed:
            return
        self._closed = True
        self._shared_rollout.clear()
        self._shared.clear()
        self._my_next_states = None
        if self._rank > 0 and getattr(self._agent, "memory", None) is not None:
            for k in self._tensor_names:
                self._agent.memory.tensors.pop(k, None)
        self._model_views_f32 = []
        self._model_views_f64 = []
        if self._rank > 0:
            self._buf_f32 = None
            self._buf_f64 = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
