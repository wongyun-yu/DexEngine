"""File-backed ownership of Stage 4 work, heartbeat renewal, recovery and scratch protection.

A claim is published with its entire payload. A worker must publish the next state before releasing
the claim so that a crash leaves at least one record of the work.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import shutil
import signal
import socket
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path

from dexengine.core.atomic import write_atomic

DEFAULT_CLAIM_TTL_S = 300.0
SCRATCH_SENTINELS: tuple[str, ...] = ("F0_IN_PROGRESS", "WAITING", "CLAIMED", ".active_lease")


def read_int(path: Path) -> int:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return 0
    return int(raw) if raw.isdigit() else 0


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


def _read_claim(path: Path) -> dict | None:
    """Only a missing claim means the work has already moved. Propagate storage and decoding errors."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def write_json_atomic(path: Path, payload: dict) -> None:
    write_atomic(path, json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")


def create_exclusive_json(path: Path, payload: dict) -> bool:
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
        self._handoff_pending = False
        self._meta: dict = dict(_meta or {})
        self._prev_signals: dict[int, object] = {}

    @classmethod
    def from_path(cls, path: Path, *, max_failures: int = 3) -> ClaimLease:
        """Wrap an existing lease file path for heartbeat, release, or fail_and_release."""
        p = Path(path)
        meta = _read_claim(p) or {}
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
        if not create_exclusive_json(self.path, meta):
            return False
        self._meta = meta
        self._acquired = True
        self._released = False
        self._handoff_pending = False
        return True

    @property
    def meta(self) -> dict:
        return dict(self._meta)

    @property
    def released(self) -> bool:
        return self._released or not self.path.is_file()

    def read(self) -> dict | None:
        """Read current lease JSON metadata from disk (None if released/missing)."""
        doc = _read_claim(self.path)
        if doc is not None:
            self._meta = doc
        return doc

    def update(self, extra: dict) -> dict:
        """Atomically merge `extra` metadata into an active lease file."""
        doc = self.read() or dict(self._meta)
        doc.update(extra)
        write_json_atomic(self.path, doc)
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
        write_json_atomic(self.path, doc)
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
        """Release after the retry or failure record is durable. Leave the claim recoverable on a write error."""
        self._handoff_pending = True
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
        publish = on_terminal_fail if terminal else on_retry_requeue
        if publish is not None:
            publish(doc)
        self.release()
        self._handoff_pending = False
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
                if not self._handoff_pending:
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
            if not self._released and not self._handoff_pending:
                self.release()
        finally:
            self._restore_signal_handlers()


def _claim_bundle_id(path: Path, doc: dict | None = None) -> str:
    if doc and doc.get("bundle_id"):
        return str(doc["bundle_id"])
    return path.stem.removesuffix(".claim")


def heartbeat_time(doc: dict) -> float:
    """Accept old claim files written before heartbeat_at was added."""
    return float(doc.get("heartbeat_at", doc.get("heartbeat", doc.get("acquired_at", doc.get("claimed_at", 0.0)))))


def _claim_stale_reason(
    doc: dict,
    *,
    ttl_s: float,
    now: float,
    cur_host: str,
    pid_alive: Callable[[int], bool],
) -> tuple[str | None, float]:
    age = max(0.0, now - heartbeat_time(doc))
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
        except ValueError:
            # An unreadable mount can leave a valid claim untouched for longer than its TTL.
            # Only malformed JSON goes through the corrupt-file path.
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
            pid = read_int(pf)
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
