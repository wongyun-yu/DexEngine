"""Resource admission for Stage 4 workers.

Under a single file lock, serve tickets in arrival order, reap dead owners and reserve host and GPU
memory. Heavy stages run exclusively unless configured otherwise. Bundle ownership lives in claims.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import json
import os
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

from dexengine.record.pipeline.claims import (
    DEFAULT_CLAIM_TTL_S,
    SCRATCH_SENTINELS,
    ClaimLease,
    active_lease_bundles,
    is_pid_alive,
    prune_orphan_scratch,
    read_int,
    reconcile_stale_claims,
)
from dexengine.record.pipeline.claims import write_json_atomic as _write_json_atomic

# Keep the public claim API available to launchers that import gate directly.
__all__ = [
    "DEFAULT_CLAIM_TTL_S",
    "HEAVY_RAM_STAGES",
    "SCRATCH_SENTINELS",
    "ClaimLease",
    "GateConfig",
    "GpuSnapshot",
    "MemSnapshot",
    "ResourceGate",
    "active_lease_bundles",
    "is_pid_alive",
    "prune_orphan_scratch",
    "query_gpu_snapshot",
    "read_mem_snapshot",
    "reconcile_stale_claims",
]

#: Heavy host-RAM phases that must not silently overlap inside the same pod/cgroup.
HEAVY_RAM_STAGES: frozenset[str] = frozenset({"record", "aug", "bake", "place_gen", "lerobot:stats"})


@dataclasses.dataclass(frozen=True)
class MemSnapshot:
    """Container cgroup + host memory snapshot in GiB."""

    rss_gb: float
    current_gb: float
    limit_gb: float  # 0.0 when no cgroup cap (bare-metal host)
    host_avail_gb: float


@dataclasses.dataclass(frozen=True)
class GpuSnapshot:
    """Live per-GPU memory snapshot in MiB."""

    index: int
    uuid: str
    total_mib: int
    used_mib: int
    pid_vram_mib: dict[int, int]


@dataclasses.dataclass(frozen=True)
class GateConfig:
    """Resource admission policy for one worker slot."""

    lock_dir: Path
    need_ram_gb: float = 0.0
    ram_margin_gb: float = 5.0
    min_host_avail_gb: float = 0.0
    need_vram_mib: int = 0
    gpu_headroom_mib: int = 2500
    cap_vram_mib: int = 0  # 0 = no co-tenancy cap (full card minus gpu_headroom_mib)
    max_concurrent_by_stage: dict[str, int] = dataclasses.field(default_factory=dict)
    exclusive_heavy_stages: bool = True  # serialize HEAVY_RAM_STAGES so record/aug/bake/place_gen/stats never overlap
    heavy_stages: frozenset[str] = HEAVY_RAM_STAGES
    account_reserved_ram: bool = False  # if True, count max(cgroup anon+shmem, sum(live ram_gb)) against cgroup limit
    poll_s: float = 10.0
    timeout_s: float = 0.0  # 0 = wait indefinitely


def _read_stat_sum(path: Path, keys: tuple[str, ...]) -> int:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0
    total = 0
    for ln in lines:
        parts = ln.split()
        if len(parts) >= 2 and parts[0] in keys and parts[1].isdigit():
            total += int(parts[1])
    return total


def read_mem_snapshot(
    cgroup_v2: Path = Path("/sys/fs/cgroup"),
    cgroup_v1: Path = Path("/sys/fs/cgroup/memory"),
    meminfo: Path = Path("/proc/meminfo"),
) -> MemSnapshot:
    """Read cgroup v2/v1 RSS+limit and host `/proc/meminfo` `MemAvailable` in GiB."""
    gib = float(1024**3)
    limit_b = read_int(cgroup_v2 / "memory.max")
    if limit_b > 0:
        cur_b = read_int(cgroup_v2 / "memory.current")
        rss_b = _read_stat_sum(cgroup_v2 / "memory.stat", ("anon", "shmem")) or cur_b
    else:
        lim1 = read_int(cgroup_v1 / "memory.limit_in_bytes")
        limit_b = lim1 if 0 < lim1 < 9_000_000_000_000_000 else 0
        cur_b = read_int(cgroup_v1 / "memory.usage_in_bytes") if limit_b else 0
        rss_b = (_read_stat_sum(cgroup_v1 / "memory.stat", ("rss", "shmem")) or cur_b) if limit_b else 0

    avail_kb = 0
    try:
        for ln in meminfo.read_text(encoding="utf-8").splitlines():
            if ln.startswith("MemAvailable:"):
                avail_kb = int(ln.split()[1])
                break
    except (OSError, ValueError):
        avail_kb = 0
    return MemSnapshot(
        rss_gb=round(rss_b / gib, 2),
        current_gb=round(cur_b / gib, 2),
        limit_gb=round(limit_b / gib, 2),
        host_avail_gb=round(avail_kb / (1024.0 * 1024.0), 2),
    )


def query_gpu_snapshot(gpu_idx: int) -> GpuSnapshot | None:
    """Query `nvidia-smi` for total/used VRAM and per-PID VRAM on `gpu_idx` (None if unavailable)."""
    try:
        g_out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu_idx),
                "--query-gpu=index,uuid,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not g_out:
            return None
        idx_s, g_uuid, tot_s, used_s = [p.strip() for p in g_out.splitlines()[0].split(",")[:4]]
        app_out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    pid_vram: dict[int, int] = {}
    for ln in app_out.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 3 and parts[1] == g_uuid and parts[0].isdigit() and parts[2].isdigit():
            pid = int(parts[0])
            pid_vram[pid] = pid_vram.get(pid, 0) + int(parts[2])
    return GpuSnapshot(
        index=int(idx_s),
        uuid=g_uuid,
        total_mib=int(tot_s),
        used_mib=int(used_s),
        pid_vram_mib=pid_vram,
    )


def _safe_tok(name: str) -> str:
    return name.replace(":", "_").replace("/", "_")


class ResourceGate:
    """Flock-serialized FIFO RAM + per-GPU VRAM reservation gate (zero `ps | grep`, zero self-match)."""

    def __init__(
        self,
        cfg: GateConfig,
        *,
        mem_probe: Callable[[], MemSnapshot] = read_mem_snapshot,
        gpu_probe: Callable[[int], GpuSnapshot | None] = query_gpu_snapshot,
        pid_alive: Callable[[int], bool] = is_pid_alive,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.cfg = cfg
        self.lock_dir = Path(cfg.lock_dir)
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        self._mem_probe = mem_probe
        self._gpu_probe = gpu_probe
        self._pid_alive = pid_alive
        self._clock = clock
        self._sleep = sleep_fn

    def _live_reservations(self) -> list[dict]:
        live: list[dict] = []
        for f in sorted(self.lock_dir.glob("res_*.json")):
            try:
                doc = json.loads(f.read_text(encoding="utf-8"))
                pid = int(doc.get("pid", 0))
            except (OSError, ValueError):
                f.unlink(missing_ok=True)
                continue
            if not self._pid_alive(pid):
                f.unlink(missing_ok=True)
                continue
            live.append(doc)
        return live

    def _live_tickets(self) -> list[tuple[int, Path, dict]]:
        """Live FIFO waiting tickets sorted strictly by monotonic sequence number (dead waiter tickets auto-reap)."""
        live: list[tuple[int, Path, dict]] = []
        for f in sorted(self.lock_dir.glob("ticket_*.json")):
            try:
                doc = json.loads(f.read_text(encoding="utf-8"))
                pid = int(doc.get("pid", 0))
                seq = int(doc.get("seq", 0))
            except (OSError, ValueError):
                f.unlink(missing_ok=True)
                continue
            if not self._pid_alive(pid):
                f.unlink(missing_ok=True)
                continue
            live.append((seq, f, doc))
        live.sort(key=lambda item: (item[0], item[1].name))
        return live

    def _next_ticket_seq(self, live_tickets: list[tuple[int, Path, dict]]) -> int:
        seq_file = self.lock_dir / "ticket_seq.txt"
        stored = read_int(seq_file)
        highest = max((s for s, _p, _d in live_tickets), default=0)
        nxt = max(stored, highest) + 1
        tmp = seq_file.with_name(f".{seq_file.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(f"{nxt}\n", encoding="utf-8")
        os.replace(tmp, seq_file)
        return nxt

    def _enqueue_ticket(
        self,
        *,
        stage: str,
        gpu: int | None,
        ram_need: float,
        vram_need: int,
        pid: int,
    ) -> tuple[Path, int]:
        lock_file = self.lock_dir / "resource_gate.lock"
        with open(lock_file, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                tickets = self._live_tickets()
                seq = self._next_ticket_seq(tickets)
                tid = threading.get_ident()
                tok = uuid.uuid4().hex[:6]
                tpath = self.lock_dir / f"ticket_{seq:012d}_{pid}_{tid}_{tok}.json"
                _write_json_atomic(
                    tpath,
                    {
                        "seq": seq,
                        "pid": pid,
                        "tid": tid,
                        "stage": stage,
                        "gpu": gpu,
                        "ram_gb": ram_need,
                        "vram_mib": vram_need,
                        "enqueued_at": time.time(),
                    },
                )
                return tpath, seq
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _ticket_contends(
        self,
        t_doc: dict,
        *,
        stage: str,
        gpu: int | None,
        ram_need: float,
        vram_need: int,
        stage_cap: int,
    ) -> bool:
        t_stage = str(t_doc.get("stage") or "")
        t_gpu = t_doc.get("gpu")
        t_ram = float(t_doc.get("ram_gb") or 0.0)
        t_vram = int(t_doc.get("vram_mib") or 0)
        if t_stage == stage and (stage_cap > 0 or t_gpu == gpu):
            return True
        if self.cfg.exclusive_heavy_stages and stage in self.cfg.heavy_stages and t_stage in self.cfg.heavy_stages:
            return True
        if gpu is not None and t_gpu == gpu and vram_need > 0 and t_vram > 0:
            return True
        return ram_need > 0 and t_ram > 0

    def _check_ram(self, mem: MemSnapshot, need_ram_gb: float, live: list[dict] | None = None) -> tuple[bool, str]:
        eff_rss = mem.rss_gb
        if self.cfg.account_reserved_ram and live:
            reserved_gb = sum(float(r.get("ram_gb") or 0.0) for r in live)
            eff_rss = max(eff_rss, reserved_gb)
        if mem.limit_gb > 0:
            allow_gb = mem.limit_gb - self.cfg.ram_margin_gb - need_ram_gb
            if eff_rss > allow_gb:
                return False, f"cgroup rss={eff_rss:.1f}G > allow={allow_gb:.1f}G (limit={mem.limit_gb:.1f}G)"
        if self.cfg.min_host_avail_gb > 0 and mem.host_avail_gb < self.cfg.min_host_avail_gb:
            return False, f"host_avail={mem.host_avail_gb:.1f}G < min={self.cfg.min_host_avail_gb:.1f}G"
        return True, f"ram_ok(rss={eff_rss:.1f}G,avail={mem.host_avail_gb:.1f}G)"

    def _check_gpu(self, gpu: int | None, need_vram_mib: int, live: list[dict]) -> tuple[bool, str]:
        if gpu is None or need_vram_mib <= 0:
            return True, "gpu_n/a"
        snap = self._gpu_probe(gpu)
        if snap is None:
            return True, f"gpu={gpu}:no_smi"
        our_res = [r for r in live if r.get("gpu") == gpu]
        our_pids = {int(r["pid"]) for r in our_res}
        # Effective VRAM for our active processes = max(measured, reserved_floor) over full process lifetime!
        eff_our = 0
        for r in our_res:
            pid = int(r["pid"])
            floor = int(r.get("vram_mib", 0))
            eff_our += max(snap.pid_vram_mib.get(pid, 0), floor)
        foreign = sum(v for p, v in snap.pid_vram_mib.items() if p not in our_pids)
        eff_total = max(snap.used_mib, eff_our + foreign)
        card_limit = snap.total_mib - self.cfg.gpu_headroom_mib
        if eff_total + need_vram_mib > card_limit:
            return False, f"gpu={gpu} eff_total={eff_total}+{need_vram_mib} > card_limit={card_limit}M"
        if self.cfg.cap_vram_mib > 0 and eff_our + need_vram_mib > self.cfg.cap_vram_mib:
            return False, f"gpu={gpu} eff_our={eff_our}+{need_vram_mib} > cap={self.cfg.cap_vram_mib}M"
        return True, f"gpu={gpu}_ok(eff_our={eff_our}M,eff_tot={eff_total}/{snap.total_mib}M)"

    def try_acquire_once(
        self,
        *,
        stage: str,
        gpu: int | None = None,
        need_ram_gb: float | None = None,
        need_vram_mib: int | None = None,
        owner_pid: int | None = None,
        ticket_path: Path | None = None,
        ticket_seq: int | None = None,
    ) -> tuple[Path | None, str]:
        """Single atomic flock-protected FIFO admission check; returns (res_file, reason)."""
        ram_need = self.cfg.need_ram_gb if need_ram_gb is None else float(need_ram_gb)
        vram_need = self.cfg.need_vram_mib if need_vram_mib is None else int(need_vram_mib)
        pid = os.getpid() if owner_pid is None else int(owner_pid)
        stage_cap = self.cfg.max_concurrent_by_stage.get(stage, 0)
        lock_file = self.lock_dir / "resource_gate.lock"
        with open(lock_file, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                tickets = self._live_tickets()
                my_seq = float("inf") if ticket_seq is None else ticket_seq
                for t_seq, t_path, t_doc in tickets:
                    if ticket_path is not None and t_path == ticket_path:
                        break
                    if t_seq < my_seq and self._ticket_contends(
                        t_doc,
                        stage=stage,
                        gpu=gpu,
                        ram_need=ram_need,
                        vram_need=vram_need,
                        stage_cap=stage_cap,
                    ):
                        return None, f"fifo_wait(ahead={t_seq},mine={ticket_seq})"
                live = self._live_reservations()
                if stage_cap > 0:
                    active_stage = sum(1 for r in live if r.get("stage") == stage)
                    if active_stage >= stage_cap:
                        return None, f"stage={stage} active={active_stage}>={stage_cap}"
                if self.cfg.exclusive_heavy_stages and stage in self.cfg.heavy_stages:
                    for r in live:
                        if r.get("stage") in self.cfg.heavy_stages:
                            return (
                                None,
                                f"heavy_stage_exclusive: active={r.get('stage')}(pid={r.get('pid')}) blocks {stage}",
                            )
                ok_ram, ram_msg = self._check_ram(self._mem_probe(), ram_need, live)
                if not ok_ram:
                    return None, ram_msg
                ok_gpu, gpu_msg = self._check_gpu(gpu, vram_need, live)
                if not ok_gpu:
                    return None, gpu_msg
                tok = uuid.uuid4().hex[:8]
                g_tag = "cpu" if gpu is None else f"g{gpu}"
                res_path = self.lock_dir / f"res_{_safe_tok(stage)}_{g_tag}_{pid}_{tok}.json"
                _write_json_atomic(
                    res_path,
                    {
                        "pid": pid,
                        "stage": stage,
                        "gpu": gpu,
                        "ram_gb": ram_need,
                        "vram_mib": vram_need,
                        "created_at": time.time(),
                    },
                )
                if ticket_path is not None:
                    ticket_path.unlink(missing_ok=True)
                return res_path, f"ADMIT {stage} {ram_msg} {gpu_msg}"
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    @contextlib.contextmanager
    def acquire(
        self,
        *,
        stage: str,
        gpu: int | None = None,
        need_ram_gb: float | None = None,
        need_vram_mib: int | None = None,
        owner_pid: int | None = None,
    ) -> Iterator[Path]:
        """Block in strict FIFO ticket order until resources are admitted (or `timeout_s` expires)."""
        ram_need = self.cfg.need_ram_gb if need_ram_gb is None else float(need_ram_gb)
        vram_need = self.cfg.need_vram_mib if need_vram_mib is None else int(need_vram_mib)
        pid = os.getpid() if owner_pid is None else int(owner_pid)
        ticket_path, ticket_seq = self._enqueue_ticket(
            stage=stage, gpu=gpu, ram_need=ram_need, vram_need=vram_need, pid=pid
        )
        t0 = self._clock()
        res_path: Path | None = None
        last_reason = ""
        try:
            while res_path is None:
                res_path, last_reason = self.try_acquire_once(
                    stage=stage,
                    gpu=gpu,
                    need_ram_gb=ram_need,
                    need_vram_mib=vram_need,
                    owner_pid=pid,
                    ticket_path=ticket_path,
                    ticket_seq=ticket_seq,
                )
                if res_path is not None:
                    break
                if self.cfg.timeout_s > 0 and (self._clock() - t0) >= self.cfg.timeout_s:
                    raise TimeoutError(f"[RESOURCE_GATE] timed out after {self.cfg.timeout_s}s: {last_reason}")
                self._sleep(max(0.01, self.cfg.poll_s))
        finally:
            ticket_path.unlink(missing_ok=True)
        try:
            yield res_path
        finally:
            res_path.unlink(missing_ok=True)
