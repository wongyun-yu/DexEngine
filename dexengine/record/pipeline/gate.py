"""Flock-serialized cgroup RAM & per-GPU VRAM admission gate + atomic ClaimLease for Stage-4 workers (v0.6).

Replaces ad-hoc bash `ps | grep` gates (`pod_record_gate.sh`, host record/stepb gates) and bare lock files with one
unit-tested Python module that prevents polling starvation, heavy-RAM OOM overlap, and orphan bundle claims by
construction (for both full campaigns and partial/single-bundle runs):

  1. Atomic `fcntl.flock` around FIFO ticket queue + admission check + reservation file creation.
  2. Strict FIFO ticket ordering for contending waiters (eliminates 8 s polling starvation / thundering herd);
     dead waiter tickets auto-reap via `os.kill(pid, 0)`.
  3. Live PID liveness verification (`os.kill(pid, 0)`) — dead/OOMKilled reservations auto-reap.
  4. Lifetime `max(measured_vram, stage_floor_mib)` accounting per active reservation on each GPU.
  5. Cgroup v2/v1 `anon+shmem` memory limit awareness + bare-metal `/proc/meminfo` `MemAvailable` guard +
     heavy-phase exclusivity (`HEAVY_RAM_STAGES`: `record`, `aug`, `bake`, `place_gen`, `lerobot:stats` never
     silently overlap in the same pod).
  6. `ClaimLease` + `reconcile_stale_claims(claims_root, ttl_s=300)`: atomic hardlink/O_EXCL JSON lease metadata
     (`owner`, `host`, `pid`, `acquired_at`, `heartbeat_at`, `ttl_s`, `stage`), context-manager & signal/exception-safe
     teardown, guaranteed release on terminal failure (`fail_and_release`), and automatic stale TTL / dead same-host
     PID reclamation.
  7. Active-lease scratch guards (`active_lease_bundles`, `prune_orphan_scratch`) so cleanup never wipes queued,
     waiting, F0-in-progress, or actively leased bundle directories.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

#: Heavy host-RAM phases that must not silently overlap inside the same pod/cgroup.
HEAVY_RAM_STAGES: frozenset[str] = frozenset({"record", "aug", "bake", "place_gen", "lerobot:stats"})
DEFAULT_CLAIM_TTL_S = 300.0
SCRATCH_SENTINELS: tuple[str, ...] = ("F0_IN_PROGRESS", "WAITING", "CLAIMED", ".active_lease")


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


def _read_int(path: Path) -> int:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return 0
    return int(raw) if raw.isdigit() else 0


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
    limit_b = _read_int(cgroup_v2 / "memory.max")
    if limit_b > 0:
        cur_b = _read_int(cgroup_v2 / "memory.current")
        rss_b = _read_stat_sum(cgroup_v2 / "memory.stat", ("anon", "shmem")) or cur_b
    else:
        lim1 = _read_int(cgroup_v1 / "memory.limit_in_bytes")
        limit_b = lim1 if 0 < lim1 < 9_000_000_000_000_000 else 0
        cur_b = _read_int(cgroup_v1 / "memory.usage_in_bytes") if limit_b else 0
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


def is_pid_alive(pid: int) -> bool:
    """True if process `pid` exists (non-zombie check when `/proc/<pid>/stat` is readable)."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        st = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        state = st.rsplit(")", 1)[-1].split()[0]
        return state != "Z"
    except (OSError, IndexError):
        return True


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _create_exclusive_json(path: Path, payload: dict) -> bool:
    """Create `path` atomically with full JSON content (zero partial-read window via hardlink; O_EXCL fallback)."""
    raw = json.dumps(payload, indent=1, ensure_ascii=False)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}")
    try:
        tmp.write_text(raw, encoding="utf-8")
        try:
            os.link(tmp, path)
            return True
        except FileExistsError:
            return False
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.EXDEV, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EACCES):
                raise
    finally:
        tmp.unlink(missing_ok=True)
    # Fallback for filesystems without hardlink support
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    try:
        os.write(fd, raw.encode("utf-8"))
    finally:
        os.close(fd)
    return True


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
        stored = _read_int(seq_file)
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

    def _check_gpu(
        self, gpu: int | None, need_vram_mib: int, live: list[dict]
    ) -> tuple[bool, str]:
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


class ClaimLease:
    """Atomic POSIX/NFS-safe bundle claim lease with heartbeat, signal/exception teardown, and terminal release.

    Works both standalone (single/partial bundle runs) and inside `StageQueue` (full multi-pod campaigns).
    """

    def __init__(
        self,
        claims_root: Path,
        bundle_id: str,
        *,
        owner: str | None = None,
        stage: str = "claimed",
        ttl_s: float = DEFAULT_CLAIM_TTL_S,
        max_failures: int = 3,
        extra: dict | None = None,
        host: str | None = None,
        pid: int | None = None,
        suffix: str = ".json",
        handle_signals: bool = True,
        _acquired: bool = False,
        _meta: dict | None = None,
    ):
        self.claims_root = Path(claims_root)
        self.bundle_id = str(bundle_id)
        self.suffix = suffix
        self.path = self.claims_root / f"{self.bundle_id}{suffix}"
        self.host = socket.gethostname() if host is None else str(host)
        self.pid = os.getpid() if pid is None else int(pid)
        self.owner = owner or f"{stage}@{self.host}:{self.pid}"
        self.stage = str(stage)
        self.ttl_s = max(1.0, float(ttl_s))
        self.max_failures = max(1, int(max_failures))
        self.extra = dict(extra or {})
        self.handle_signals = bool(handle_signals)
        self._acquired = _acquired
        self._released = False
        self._meta: dict = dict(_meta or {})
        self._prev_signals: dict[int, object] = {}

    @classmethod
    def from_path(cls, path: Path, *, max_failures: int = 3) -> ClaimLease:
        """Wrap an existing lease file path for heartbeat, release, or fail_and_release."""
        p = Path(path)
        meta: dict = {}
        with contextlib.suppress(OSError, ValueError):
            meta = json.loads(p.read_text(encoding="utf-8"))
        bid = str(meta.get("bundle_id") or p.stem.removesuffix(".claim"))
        suffix = p.name[len(bid) :] if p.name.startswith(bid) else p.suffix
        return cls(
            p.parent,
            bid,
            owner=meta.get("owner") or meta.get("worker"),
            stage=str(meta.get("stage") or p.parent.name),
            ttl_s=float(meta.get("ttl_s") or DEFAULT_CLAIM_TTL_S),
            max_failures=int(meta.get("max_failures") or max_failures),
            host=meta.get("host"),
            pid=int(meta["pid"]) if meta.get("pid") else None,
            suffix=suffix or ".json",
            handle_signals=False,
            _acquired=p.is_file(),
            _meta=meta,
        )

    @classmethod
    def acquire(
        cls,
        claims_root: Path,
        bundle_id: str,
        *,
        owner: str | None = None,
        stage: str = "claimed",
        ttl_s: float = DEFAULT_CLAIM_TTL_S,
        max_failures: int = 3,
        extra: dict | None = None,
        host: str | None = None,
        pid: int | None = None,
        now: float | None = None,
        suffix: str = ".json",
        handle_signals: bool = True,
    ) -> ClaimLease | None:
        """Atomically create a claim lease file with JSON metadata; returns None if already claimed."""
        lease = cls(
            claims_root,
            bundle_id,
            owner=owner,
            stage=stage,
            ttl_s=ttl_s,
            max_failures=max_failures,
            extra=extra,
            host=host,
            pid=pid,
            suffix=suffix,
            handle_signals=handle_signals,
        )
        return lease if lease._try_acquire(now=now) else None

    def _build_meta(self, now: float | None = None) -> dict:
        t = time.time() if now is None else float(now)
        doc = dict(self.extra)
        doc.update(
            bundle_id=self.bundle_id,
            owner=self.owner,
            host=self.host,
            pid=self.pid,
            acquired_at=t,
            heartbeat_at=t,
            ttl_s=self.ttl_s,
            stage=self.stage,
            fail_count=int(doc.get("fail_count", 0)),
            max_failures=self.max_failures,
        )
        return doc

    def _try_acquire(self, now: float | None = None) -> bool:
        self.claims_root.mkdir(parents=True, exist_ok=True)
        meta = self._build_meta(now=now)
        if not _create_exclusive_json(self.path, meta):
            return False
        self._meta = meta
        self._acquired = True
        self._released = False
        return True

    @property
    def meta(self) -> dict:
        return dict(self._meta)

    @property
    def released(self) -> bool:
        return self._released or not self.path.is_file()

    def read(self) -> dict | None:
        """Read current lease JSON metadata from disk (None if released/missing)."""
        if not self.path.is_file():
            return None
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        self._meta = doc
        return doc

    def update(self, extra: dict) -> dict:
        """Atomically merge `extra` metadata into an active lease file."""
        doc = self.read() or dict(self._meta)
        doc.update(extra)
        _write_json_atomic(self.path, doc)
        self._meta = doc
        return doc

    def heartbeat(self, now: float | None = None) -> float:
        """Atomically update `heartbeat_at` (and legacy `heartbeat` if present); raises FileNotFoundError if gone."""
        if not self.path.is_file():
            raise FileNotFoundError(f"claim lease already released: {self.path}")
        doc = json.loads(self.path.read_text(encoding="utf-8"))
        t = time.time() if now is None else float(now)
        doc["heartbeat_at"] = t
        if "heartbeat" in doc:
            doc["heartbeat"] = t
        _write_json_atomic(self.path, doc)
        self._meta = doc
        return t

    def release(self) -> bool:
        """Atomically remove the claim file (idempotent); returns True iff a file was removed."""
        existed = self.path.is_file()
        self.path.unlink(missing_ok=True)
        self._released = True
        return existed

    def commit(self) -> bool:
        """Release the claim after work has been atomically promoted to the next stage/done."""
        return self.release()

    def fail_and_release(
        self,
        error: str,
        *,
        fail_count: int | None = None,
        max_failures: int | None = None,
        on_retry_requeue: Callable[[dict], None] | None = None,
        on_terminal_fail: Callable[[dict], None] | None = None,
    ) -> dict:
        """Record failure and ALWAYS release the claim so a local failure never strands an orphan lock."""
        doc = self.read() or dict(self._meta) or {"bundle_id": self.bundle_id, "stage": self.stage}
        cap = max(1, int(self.max_failures if max_failures is None else max_failures))
        fc = int(doc.get("fail_count", 0)) + 1 if fail_count is None else int(fail_count)
        terminal = fc >= cap
        doc.update(
            bundle_id=self.bundle_id,
            fail_count=fc,
            max_failures=cap,
            terminal=terminal,
            last_error=str(error),
            error=str(error),
            failed_stage=doc.get("stage", self.stage),
            failed_at=time.time(),
        )
        try:
            if terminal:
                if on_terminal_fail is not None:
                    on_terminal_fail(doc)
            elif on_retry_requeue is not None:
                on_retry_requeue(doc)
        finally:
            self.release()
        return {
            "bundle_id": self.bundle_id,
            "fail_count": fc,
            "max_failures": cap,
            "terminal": terminal,
            "released": True,
            "error": str(error),
        }

    def _install_signal_handlers(self) -> None:
        if not self.handle_signals or threading.current_thread() is not threading.main_thread():
            return
        for sig in (signal.SIGTERM, signal.SIGINT):
            prev = signal.getsignal(sig)
            self._prev_signals[sig] = prev

            def _handler(signum, frame, _prev=prev):
                self.release()
                if callable(_prev):
                    _prev(signum, frame)
                elif _prev == signal.SIG_DFL:
                    signal.signal(signum, signal.SIG_DFL)
                    os.kill(os.getpid(), signum)

            signal.signal(sig, _handler)

    def _restore_signal_handlers(self) -> None:
        if not self._prev_signals:
            return
        if threading.current_thread() is threading.main_thread():
            for sig, prev in self._prev_signals.items():
                with contextlib.suppress(ValueError, OSError):
                    signal.signal(sig, prev)
        self._prev_signals.clear()

    def __enter__(self) -> ClaimLease:
        if not self._acquired and not self._try_acquire():
            raise FileExistsError(f"claim already held: {self.path}")
        self._install_signal_handlers()
        return self

    def __exit__(self, *_exc) -> None:
        try:
            if not self._released:
                self.release()
        finally:
            self._restore_signal_handlers()


def _claim_bundle_id(path: Path, doc: dict | None = None) -> str:
    if doc and doc.get("bundle_id"):
        return str(doc["bundle_id"])
    return path.stem.removesuffix(".claim")


def _claim_stale_reason(
    doc: dict,
    *,
    ttl_s: float,
    now: float,
    cur_host: str,
    pid_alive: Callable[[int], bool],
) -> tuple[str | None, float]:
    hb = float(doc.get("heartbeat_at", doc.get("heartbeat", doc.get("acquired_at", doc.get("claimed_at", 0.0)))))
    age = max(0.0, now - hb)
    claim_host = str(doc.get("host") or "")
    claim_pid = int(doc.get("pid") or 0)
    if claim_host and claim_host == cur_host and claim_pid > 0 and not pid_alive(claim_pid):
        return "dead_pid", age
    doc_ttl = float(doc.get("ttl_s") or 0.0)
    eff_ttl = min(float(ttl_s), doc_ttl) if doc_ttl > 0 else float(ttl_s)
    if age > eff_ttl:
        return "ttl_expired", age
    return None, age


def reconcile_stale_claims(
    claims_root: Path,
    ttl_s: float = DEFAULT_CLAIM_TTL_S,
    *,
    now: float | None = None,
    host: str | None = None,
    pid_alive: Callable[[int], bool] = is_pid_alive,
    done_ids: set[str] | Callable[[str], bool] | None = None,
    on_reclaim: Callable[[dict, str], None] | None = None,
) -> list[dict]:
    """Automatically release any undone claim whose heartbeat_at > ttl_s or whose same-host PID is dead."""
    root = Path(claims_root)
    if not root.is_dir():
        return []
    t = time.time() if now is None else float(now)
    cur_host = socket.gethostname() if host is None else str(host)
    released: list[dict] = []
    for f in sorted(root.glob("*.json")):
        if f.name.startswith("."):
            continue
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            try:
                age = max(0.0, t - f.stat().st_mtime)
            except OSError:
                continue
            if age > max(5.0, float(ttl_s)):
                f.unlink(missing_ok=True)
                released.append(
                    {
                        "bundle_id": _claim_bundle_id(f),
                        "path": str(f),
                        "reason": "corrupt",
                        "owner": None,
                        "host": None,
                        "pid": 0,
                        "age_s": round(age, 2),
                        "stage": root.name,
                    }
                )
            continue
        bid = _claim_bundle_id(f, doc)
        is_done = done_ids(bid) if callable(done_ids) else (bid in done_ids if done_ids is not None else False)
        if is_done:
            continue
        reason, age = _claim_stale_reason(doc, ttl_s=ttl_s, now=t, cur_host=cur_host, pid_alive=pid_alive)
        if reason is None:
            continue
        if on_reclaim is not None:
            on_reclaim(doc, reason)
        f.unlink(missing_ok=True)
        released.append(
            {
                "bundle_id": bid,
                "path": str(f),
                "reason": reason,
                "owner": doc.get("owner") or doc.get("worker"),
                "host": doc.get("host"),
                "pid": int(doc.get("pid") or 0),
                "age_s": round(age, 2),
                "stage": doc.get("stage") or root.name,
            }
        )
    return released


def _iter_claim_dirs(claims_roots: Path | Iterable[Path]) -> list[tuple[str, Path]]:
    roots = [Path(claims_roots)] if isinstance(claims_roots, (str, Path)) else [Path(r) for r in claims_roots]
    out: list[tuple[str, Path]] = []
    for r in roots:
        if not r.is_dir():
            continue
        if any((r / st).is_dir() for st in ("pending", "cpu_claimed", "gpu_ready", "gpu_claimed")):
            out.extend(("waiting", r / st) for st in ("pending", "gpu_ready") if (r / st).is_dir())
            out.extend(("claimed", r / st) for st in ("cpu_claimed", "gpu_claimed") if (r / st).is_dir())
        else:
            kind = "waiting" if r.name in ("pending", "gpu_ready") else "claimed"
            out.append((kind, r))
    return out


def active_lease_bundles(
    claims_roots: Path | Iterable[Path],
    *,
    ttl_s: float = DEFAULT_CLAIM_TTL_S,
    now: float | None = None,
    host: str | None = None,
    pid_alive: Callable[[int], bool] = is_pid_alive,
) -> set[str]:
    """Return all bundle_ids protected by live claims OR queued/waiting stage entries (never safe to wipe)."""
    t = time.time() if now is None else float(now)
    cur_host = socket.gethostname() if host is None else str(host)
    protected: set[str] = set()
    for kind, d in _iter_claim_dirs(claims_roots):
        for f in sorted(d.glob("*.json")):
            if f.name.startswith("."):
                continue
            try:
                doc = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                # Protect unreadable/mid-write files rather than risking accidental wipe
                protected.add(_claim_bundle_id(f))
                continue
            bid = _claim_bundle_id(f, doc)
            if kind == "waiting":
                protected.add(bid)
                continue
            reason, _age = _claim_stale_reason(doc, ttl_s=ttl_s, now=t, cur_host=cur_host, pid_alive=pid_alive)
            if reason is None:
                protected.add(bid)
    return protected


def _dir_has_live_pid(d: Path, pid_alive: Callable[[int], bool], active_pids: set[int]) -> bool:
    for pfile in ("worker.pid", "f0.pid", ".pid"):
        pf = d / pfile
        if pf.is_file():
            pid = _read_int(pf)
            if pid > 0 and (pid in active_pids or pid_alive(pid)):
                return True
    lf = d / "lease.json"
    if lf.is_file():
        with contextlib.suppress(OSError, ValueError):
            doc = json.loads(lf.read_text(encoding="utf-8"))
            pid = int(doc.get("pid") or 0)
            if pid > 0 and (pid in active_pids or pid_alive(pid)):
                return True
    return False


def prune_orphan_scratch(
    scratch_root: Path,
    claims_roots: Path | Iterable[Path],
    *,
    ttl_s: float = DEFAULT_CLAIM_TTL_S,
    min_age_s: float = 60.0,
    active_pids: Iterable[int] | None = None,
    dry_run: bool = False,
    now: float | None = None,
    host: str | None = None,
    pid_alive: Callable[[int], bool] = is_pid_alive,
) -> dict[str, list[str]]:
    """Remove only verified orphaned bundle scratch dirs; NEVER wipes live leases, waiting queues, or active F0 dirs."""
    sroot = Path(scratch_root)
    if not sroot.is_dir():
        return {"removed": [], "kept_protected": [], "kept_recent": []}
    t = time.time() if now is None else float(now)
    protected = active_lease_bundles(claims_roots, ttl_s=ttl_s, now=t, host=host, pid_alive=pid_alive)
    live_pids = {int(p) for p in (active_pids or ())}
    removed: list[str] = []
    kept_protected: list[str] = []
    kept_recent: list[str] = []
    for entry in sorted(sroot.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        bid = entry.name
        if bid in protected or _dir_has_live_pid(entry, pid_alive, live_pids):
            kept_protected.append(bid)
            continue
        # Respect active F0 / waiting sentinel files within TTL
        sentinel_live = False
        for sname in SCRATCH_SENTINELS:
            sp = entry / sname
            if sp.exists():
                try:
                    if (t - sp.stat().st_mtime) <= float(ttl_s):
                        sentinel_live = True
                        break
                except OSError:
                    sentinel_live = True
                    break
        if sentinel_live:
            kept_protected.append(bid)
            continue
        try:
            age = max(0.0, t - entry.stat().st_mtime)
        except OSError:
            kept_protected.append(bid)
            continue
        if age < float(min_age_s):
            kept_recent.append(bid)
            continue
        if not dry_run:
            shutil.rmtree(entry, ignore_errors=False)
        removed.append(bid)
    return {"removed": removed, "kept_protected": kept_protected, "kept_recent": kept_recent}
