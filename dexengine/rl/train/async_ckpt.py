"""Single-thread asynchronous atomic checkpoint writer gated on nonfinite_guard.

Stages a decoupled CPU snapshot during ``agent.write_checkpoint`` (~0.8 ms, zero disk I/O), waits until
``nonfinite_guard.check_after_update`` confirms finite weights, then writes ``<path>.tmp`` -> ``os.replace`` ->
``[CKPT_SAVED]`` on a single background thread so training never stalls on disk serialization/fsync.
"""

from __future__ import annotations

import os
import queue
import sys
import threading

import torch


def _cpu_snapshot(obj):
    """Recursively detach and copy tensors onto CPU so live GPU training never races the serializer."""
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _cpu_snapshot(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_snapshot(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_snapshot(v) for v in obj)
    return obj


def _write_atomic(payload: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _worker_save(modules_cpu: dict, path: str, best_cpu: dict | None, best_path: str | None, iteration: int) -> None:
    _write_atomic(modules_cpu, path)
    if best_cpu is not None and best_path is not None:
        _write_atomic(best_cpu, best_path)
    sys.stdout.write(f"\n[CKPT_SAVED] {os.path.basename(path)} iter={iteration}\n")
    sys.stdout.flush()


def install_async_checkpoint(agent) -> bool:
    """Replace ``agent.write_checkpoint`` with a staged CPU snapshot; returns False if not applicable."""
    if getattr(agent, "checkpoint_store_separately", False):
        return False
    if int(getattr(agent, "checkpoint_interval", 0) or 0) <= 0:
        return False
    job_q: queue.Queue = queue.Queue()
    done = threading.Event()
    done.set()
    state: dict = {"pending": None, "q": job_q, "done": done, "err": None, "closed": False}

    def _loop() -> None:
        while True:
            job = job_q.get()
            if job is None:
                return
            try:
                _worker_save(*job)
            except BaseException as exc:  # noqa: BLE001 — re-raised on main thread in submit/wait
                state["err"] = exc
            finally:
                done.set()

    th = threading.Thread(target=_loop, name="dex_ckpt", daemon=True)
    th.start()
    state["thread"] = th
    agent._async_ckpt_state = state

    def _stage_checkpoint(timestep=None, timesteps=None) -> None:
        import datetime

        tag = str(timestep if timestep is not None else datetime.datetime.now().strftime("%y-%m-%d_%H-%M-%S-%f"))
        ckpt_dir = os.path.join(agent.experiment_dir, "checkpoints")
        path = os.path.join(ckpt_dir, f"agent_{tag}.pt")
        modules_cpu = {
            name: _cpu_snapshot(agent._get_internal_value(mod)) for name, mod in agent.checkpoint_modules.items()
        }
        best_cpu, best_path = None, None
        cbm = getattr(agent, "checkpoint_best_modules", None)
        if isinstance(cbm, dict) and cbm.get("modules") and not cbm.get("saved", True):
            best_cpu = {name: _cpu_snapshot(cbm["modules"][name]) for name in agent.checkpoint_modules}
            best_path = os.path.join(ckpt_dir, "best_agent.pt")
            cbm["saved"] = True
        state["pending"] = (modules_cpu, path, best_cpu, best_path)

    agent.write_checkpoint = _stage_checkpoint
    return True


def discard_pending_checkpoint(agent) -> None:
    """Drop a staged checkpoint (e.g. non-finite update) so bad weights never touch disk."""
    state = getattr(agent, "_async_ckpt_state", None)
    if state is not None:
        state["pending"] = None


def submit_pending_checkpoint(agent, iteration: int) -> bool:
    """Hand the staged checkpoint to the background writer after nonfinite_guard passed; returns True if submitted."""
    state = getattr(agent, "_async_ckpt_state", None)
    if state is None or state["pending"] is None:
        return False
    modules_cpu, path, best_cpu, best_path = state["pending"]
    state["pending"] = None
    state["done"].wait()
    if state["err"] is not None:
        exc = state["err"]
        state["err"] = None
        raise exc
    state["done"].clear()
    state["q"].put((modules_cpu, path, best_cpu, best_path, int(iteration)))
    return True


def wait_pending_checkpoint(agent, *, shutdown: bool = False) -> None:
    """Block until any in-flight background checkpoint finishes writing to disk."""
    state = getattr(agent, "_async_ckpt_state", None)
    if state is None:
        return
    try:
        state["done"].wait()
        if state["err"] is not None:
            exc = state["err"]
            state["err"] = None
            raise exc
    finally:
        if shutdown and not state["closed"]:
            state["closed"] = True
            state["q"].put(None)
            state["thread"].join()
