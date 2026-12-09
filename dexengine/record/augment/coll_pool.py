"""Bundle-shared resident ProcessPoolExecutor for augment collision gates (pre_one & post_one).

Eliminates N x ProcessPoolExecutor respawn + Pinocchio/URDF/Torso SDF cold rebuilds across clips in a bundle.
"""
from __future__ import annotations

import gc
import multiprocessing
import os
import tempfile
import threading
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.connection import Client, Listener
from pathlib import Path

ENV_COLL_SOCK = "V05_POSEAUG_COLL_SOCK"


def worker_init(initargs):
    from dexengine.core import capacity
    from dexengine.robots import urdf_load

    urdf_load.install()
    if initargs:
        capacity.worker_init(*initargs)


def _run_task(task):
    kind, arg = task
    from dexengine.record.augment import coll_check as ACK

    try:
        if kind == "pre":
            return ACK.pre_one(arg)
        if kind == "post":
            return ACK.post_one(arg)
    finally:
        gc.collect()
        try:  # [V054_MALLOC_TRIM]
            import ctypes

            ctypes.CDLL(None).malloc_trim(0)
        except Exception:
            pass
    raise ValueError(f"unknown coll_pool task kind {kind!r}")


class ResidentCollPool:
    """Owns one warm ProcessPoolExecutor and exposes a Unix-socket RPC for child place_gen processes."""

    def __init__(self, workers: int, initargs=()):
        # [V054_COLL_DEFAULTS] Safe high-concurrency defaults now that _NPZ_CACHE leak is fixed
        _cap = int(os.environ.get("V05_COLL_POOL_MAX_WORKERS", "4") or "0")
        w = max(1, int(workers))
        if _cap > 0:
            w = min(w, _cap)
        self.workers = w
        self._initargs = initargs
        self._recycle_every = int(os.environ.get("V05_COLL_POOL_RECYCLE_TASKS", "256") or "0")
        self._tasks_done = 0
        self._lock = threading.Lock()
        self._dir = Path(tempfile.mkdtemp(prefix="collpool.", dir="/tmp"))
        self.sock_path = str(self._dir / "rpc.sock")
        self._ex = self._open_pool()
        self._listener = Listener(self.sock_path, family="AF_UNIX")
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, name="coll_pool_rpc", daemon=True)
        self._thread.start()
        print(
            f"[AUG_COLL_POOL] resident pool started workers={self.workers} recycle_every={self._recycle_every} sock={self.sock_path}",
            flush=True,
        )

    def _open_pool(self):
        from dexengine.core import capacity

        cap = capacity.plan("dexengine.record.augment.coll_pool", self.workers, self.workers)
        initargs = self._initargs or cap.initargs
        return ProcessPoolExecutor(max_workers=cap.workers, initializer=worker_init, initargs=(initargs,))

    def _recycle_locked(self):
        self._ex.shutdown(wait=True)
        self._ex = self._open_pool()
        self._tasks_done = 0

    def map_tasks(self, kind: str, items: list) -> list:
        if not items:
            return []
        chunk = self._recycle_every if self._recycle_every > 0 else len(items)
        out = []
        with self._lock:
            for i in range(0, len(items), chunk):
                batch = items[i : i + chunk]
                out.extend(self._ex.map(_run_task, [(kind, it) for it in batch]))
                self._tasks_done += len(batch)
                if self._recycle_every > 0 and self._tasks_done >= self._recycle_every:
                    self._recycle_locked()
        return out

    def _handle(self, conn):
        try:
            req = conn.recv()
            kind, items = req["kind"], req["items"]
            res = self.map_tasks(kind, items)
            conn.send({"ok": True, "res": res})
        except Exception as e:
            try:
                conn.send({"ok": False, "err": f"{type(e).__name__}: {e}"})
            except Exception:
                pass
        finally:
            conn.close()

    def _serve(self):
        while not self._stop.is_set():
            try:
                conn = self._listener.accept()
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def stop(self):
        self._stop.set()
        try:
            self._listener.close()
        except Exception:
            pass
        self._ex.shutdown(wait=True, cancel_futures=True)
        try:
            Path(self.sock_path).unlink(missing_ok=True)
            self._dir.rmdir()
        except Exception:
            pass


def call_remote(kind: str, items: list) -> list | None:
    """If ENV_COLL_SOCK is active, dispatch batch to resident bundle pool; else return None."""
    sock = os.environ.get(ENV_COLL_SOCK, "").strip()
    if not sock or not os.path.exists(sock):
        return None
    with Client(sock, family="AF_UNIX") as conn:
        conn.send({"kind": kind, "items": items})
        rep = conn.recv()
    if not rep.get("ok"):
        raise RuntimeError(f"[AUG_COLL_POOL] remote {kind} failed: {rep.get('err')}")
    return rep["res"]
