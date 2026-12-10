"""Outcome-based progress & GPU-utilization watchdog for Stage-4 workers (v0.6).

Prevents silent multi-hour deadlocks (where a process stays "Running" at 0% GPU / 0 clips) by
supervising real outputs and live GPU utilization instead of PID liveness alone:

  1. Artifact progress: scans watched directories for newly created/updated Stage-4 outputs
     (`*.parquet`, `*.mp4`, `render_clip.json`, `rollouts.npz`, `RUN_DONE.json`, `F0_PREJUDGE.json`, `DONE`).
     Triggers `NO_PROGRESS_STALL` if no progress occurs for `max_no_progress_s` (default 30 min).
  2. GPU utilization: on GPU workers, triggers `GPU_IDLE_STALL` if GPU utilization stays below
     `min_gpu_util_pct` (default 5%) continuously for `max_gpu_idle_s` (default 15 min) with zero
     new artifacts produced during that idle window.
  3. Clean teardown: writes a structured JSON alert to `alert_dir` and terminates the entire
     process group (`SIGTERM` -> grace -> `SIGKILL`) so zero orphan child processes survive.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

ARTIFACT_NAMES = frozenset({"render_clip.json", "rollouts.npz", "RUN_DONE.json", "F0_PREJUDGE.json", "DONE"})
ARTIFACT_SUFFIXES = frozenset({".parquet", ".mp4"})


@dataclasses.dataclass(frozen=True)
class WatchdogConfig:
    """Thresholds for outcome-based stall detection."""

    watch_dirs: tuple[Path, ...] = ()
    gpu: int | None = None
    min_gpu_util_pct: float = 5.0
    max_gpu_idle_s: float = 900.0  # 15 min continuous GPU < 5% with 0 new artifacts
    max_no_progress_s: float = 1800.0  # 30 min with 0 new artifacts
    poll_s: float = 30.0
    kill_grace_s: float = 10.0
    alert_dir: Path | None = None


@dataclasses.dataclass(frozen=True)
class StallAlert:
    """Structured record emitted whenever a worker stalls."""

    kind: str  # "GPU_IDLE_STALL" | "NO_PROGRESS_STALL" | "STALE_QUEUE_LEASE"
    bundle_id: str
    elapsed_s: float
    artifact_count: int
    gpu: int | None
    gpu_util_pct: float | None
    detail: str
    timestamp: float


def scan_progress(watch_dirs: tuple[Path, ...]) -> tuple[int, float]:
    """Return `(artifact_count, max_mtime)` across `watch_dirs` (missing dirs safely return `(0, 0.0)`)."""
    count = 0
    latest = 0.0
    for root in watch_dirs:
        if not root.exists():
            continue
        for dp, _dns, fns in os.walk(root):
            for fn in fns:
                if fn in ARTIFACT_NAMES or Path(fn).suffix in ARTIFACT_SUFFIXES:
                    p = Path(dp) / fn
                    try:
                        mt = p.stat().st_mtime
                    except OSError:
                        continue
                    count += 1
                    if mt > latest:
                        latest = mt
    return count, latest


def query_gpu_util(gpu_idx: int) -> float | None:
    """Query live GPU utilization (%) via `nvidia-smi` (None if unavailable)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            return None
        return float(out.splitlines()[0].strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def write_alert(alert_dir: Path | None, alert: StallAlert) -> Path | None:
    """Atomically persist a StallAlert JSON under `alert_dir`."""
    if alert_dir is None:
        return None
    alert_dir.mkdir(parents=True, exist_ok=True)
    safe_bid = alert.bundle_id.replace("/", "__")
    dst = alert_dir / f"{alert.kind}_{safe_bid}_{int(alert.timestamp)}.json"
    tmp = dst.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(dataclasses.asdict(alert), indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, dst)
    return dst


def terminate_process_group(proc: subprocess.Popen, grace_s: float = 10.0) -> None:
    """Terminate a child started with `start_new_session=True` cleanly, escalating to SIGKILL."""
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        proc.terminate()
    try:
        proc.wait(timeout=max(0.1, grace_s))
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=5.0)


class ProgressWatchdog:
    """Supervises one running subprocess for GPU-idle and artifact-progress stalls."""

    def __init__(
        self,
        cfg: WatchdogConfig,
        *,
        bundle_id: str,
        proc: subprocess.Popen,
        gpu_probe: Callable[[int], float | None] = query_gpu_util,
        progress_probe: Callable[[tuple[Path, ...]], tuple[int, float]] = scan_progress,
        clock: Callable[[], float] = time.monotonic,
        on_stall: Callable[[StallAlert], None] | None = None,
    ):
        self.cfg = cfg
        self.bundle_id = bundle_id
        self.proc = proc
        self._gpu_probe = gpu_probe
        self._progress_probe = progress_probe
        self._clock = clock
        self._on_stall = on_stall
        self._stop = threading.Event()
        self.alert: StallAlert | None = None
        self._th = threading.Thread(target=self._loop, name=f"s4_wd_{bundle_id}", daemon=True)

    def _trigger(self, kind: str, elapsed_s: float, count: int, util: float | None, detail: str) -> None:
        alert = StallAlert(
            kind=kind,
            bundle_id=self.bundle_id,
            elapsed_s=round(elapsed_s, 2),
            artifact_count=count,
            gpu=self.cfg.gpu,
            gpu_util_pct=util,
            detail=detail,
            timestamp=time.time(),
        )
        self.alert = alert
        write_alert(self.cfg.alert_dir, alert)
        if self._on_stall is not None:
            self._on_stall(alert)
        terminate_process_group(self.proc, grace_s=self.cfg.kill_grace_s)

    def _loop(self) -> None:
        init_count, init_mt = self._progress_probe(self.cfg.watch_dirs)
        last_prog_t = self._clock()
        gpu_idle_since: float | None = None
        gpu_idle_count = init_count
        gpu_idle_mt = init_mt
        while not self._stop.wait(max(0.01, self.cfg.poll_s)):
            if self.proc.poll() is not None:
                return
            now = self._clock()
            cnt, mt = self._progress_probe(self.cfg.watch_dirs)
            progressed = (cnt > init_count) or (mt > init_mt)
            if progressed:
                init_count, init_mt = cnt, mt
                last_prog_t = now
            util: float | None = None
            if self.cfg.gpu is not None and self.cfg.max_gpu_idle_s > 0:
                util = self._gpu_probe(self.cfg.gpu)
                if util is not None and util < self.cfg.min_gpu_util_pct:
                    if gpu_idle_since is None or cnt > gpu_idle_count or mt > gpu_idle_mt:
                        gpu_idle_since = now
                        gpu_idle_count, gpu_idle_mt = cnt, mt
                    elif now - gpu_idle_since >= self.cfg.max_gpu_idle_s:
                        self._trigger(
                            "GPU_IDLE_STALL",
                            now - gpu_idle_since,
                            cnt,
                            util,
                            f"gpu={self.cfg.gpu} util={util:.1f}% < {self.cfg.min_gpu_util_pct:.1f}% "
                            f"for {now - gpu_idle_since:.1f}s with 0 new artifacts",
                        )
                        return
                else:
                    gpu_idle_since = None
            no_prog_s = now - last_prog_t
            if self.cfg.watch_dirs and self.cfg.max_no_progress_s > 0 and no_prog_s >= self.cfg.max_no_progress_s:
                self._trigger(
                    "NO_PROGRESS_STALL",
                    now - last_prog_t,
                    cnt,
                    util,
                    f"no new Stage-4 artifacts in {now - last_prog_t:.1f}s (count={cnt})",
                )
                return

    def __enter__(self) -> ProgressWatchdog:
        self._th.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._th.join(timeout=2.0)


def check_queue_health(
    q,
    *,
    max_stale_s: float = 1800.0,
    reclaim: bool = False,
    alert_dir: Path | None = None,
    now: float | None = None,
) -> dict:
    """Inspect active `StageQueue` claims, emit alerts for stale leases, and optionally reclaim."""
    t = time.time() if now is None else float(now)
    stale: list[dict] = []
    for stage in ("cpu_claimed", "gpu_claimed"):
        for f in sorted((q.root / stage).glob("*.json")):
            try:
                doc = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            hb = float(
                doc.get("heartbeat_at", doc.get("heartbeat", doc.get("acquired_at", doc.get("claimed_at", 0.0))))
            )
            age = t - hb
            if age > max_stale_s:
                rec = {
                    "stage": stage,
                    "bundle_id": f.stem,
                    "worker": doc.get("owner") or doc.get("worker", ""),
                    "age_s": round(age, 1),
                }
                stale.append(rec)
                write_alert(
                    alert_dir,
                    StallAlert(
                        kind="STALE_QUEUE_LEASE",
                        bundle_id=f.stem,
                        elapsed_s=age,
                        artifact_count=0,
                        gpu=None,
                        gpu_util_pct=None,
                        detail=f"stage={stage} worker={rec['worker']} heartbeat age={age:.1f}s > {max_stale_s:.1f}s",
                        timestamp=t,
                    ),
                )
    reclaimed = q.reclaim_stale(lease_s=max_stale_s, now=t) if (reclaim and stale) else {"cpu": [], "gpu": []}
    return {"stale": stale, "reclaimed": reclaimed, "counts": q.counts()}
