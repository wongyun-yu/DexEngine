"""Memory limits and hard-exit guards for the reusable Kit worker. Standard library only."""

from __future__ import annotations

import os
import shlex
import subprocess

from dexengine.record.session.persist import PERSIST_MARK

#: app close cap: the outputs and the end marker are done before the close. Measured: after 10 jobs app.close hung for
#: over 4 minutes in the replicator's stage close (AnnotatorCache.clear; cause not found, worked around). Past the cap
#: a watcher process leaves a marker and kill -9s (a separate process, not a Python thread, so it acts even when the
#: main thread holds the GIL).
CLOSE_GRACE_S = 60


#: hard-exit grace (s) on the failure path: the process ends even if the traceback, the failure line and the flush do
#: not finish in time (stdout, stderr or the main thread held by Kit).
DIE_GRACE_S = 30
#: owner watch period (s): when the owner dies, the worker ends within this time even mid-job or hung after a failure
#: (outside the idle polling of persist_kit._q_jobs).
OWNER_POLL_S = 5


class WorkerMemory:
    """Track one Kit lifetime, including the transition from visibility probes to real captures."""

    def __init__(self, cap: int, growth: float, *, reserve: int = 0):
        self.cap = cap
        self.growth = growth
        self.reserve = reserve
        self.baseline = 0
        self.captured = False

    def observe(self, rss: int, *, capture: bool) -> bool:
        """True means retire. Always enforce the hard limit, also during the first capture."""
        if rss <= 0 or (self.cap > 0 and rss > self.cap):
            return True
        if not self.baseline or (capture and not self.captured and self.cap > 0):
            # The first frame allocates writer buffers. Change the reference once, and only if
            # the absolute watchdog is enabled. Later probe or capture jobs never raise it again.
            self.baseline = rss
        self.captured |= capture
        # Finish an already verified capture before rotating. A hard kill
        # during the next scene loses the whole in-progress look group.
        low_headroom = capture and self.cap > 0 and self.reserve > 0 and self.cap - rss < self.reserve
        return low_headroom or rss > self.baseline * self.growth


def _reaper(sh: str) -> subprocess.Popen:
    """The one home of the hard-exit watchers: a separate process (not a Python thread: it acts while the main thread
    is stuck in the GIL or Kit) in a new session (not swept by the caller's session reaping; when the worker ends first,
    kill -0 is false and the watcher ends itself)."""
    # A detached close guard can outlive Kit by a minute. Inheriting server.log leaves a busy
    # .nfs file in the queue after unlink. Reopen a regular log only if the guard actually fires.
    stdout = subprocess.DEVNULL if os.path.isfile(f"/proc/{os.getpid()}/fd/1") else None
    return subprocess.Popen(
        ["sh", "-c", sh],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=stdout,
        stderr=subprocess.DEVNULL,
    )


def _hard_exit(pid: int, message: str, *, rss: bool = False) -> str:
    """Keep a failed log write inside a subshell so the guard can always stop a hung worker."""
    log = f"/proc/{pid}/fd/1"
    text = shlex.quote(message)
    if rss:
        text = f'"RSS cap exceeded: $mib"{text}'
    return (
        f"(if [ -f {log} ]; then exec >>{log}; fi; echo {shlex.quote(PERSIST_MARK)} {text}) 2>/dev/null || true; "
        f"kill -9 {pid} 2>/dev/null || true; "
    )


def arm_kill(after_s: float, why: str) -> None:
    """KILL this process if it is still alive after after_s (one marker line).

    Ignores SIGPIPE and decouples the log echo from ``kill -9`` so a closed stdout pipe cannot abort the reaper."""
    me = os.getpid()
    _reaper(
        f"trap '' PIPE; sleep {after_s}; "
        f"if kill -0 {me} 2>/dev/null; then " + _hard_exit(me, f"{why} over {after_s} s: hard exit (KILL)") + "fi"
    )


def watch_owner(owner: int) -> None:
    """KILL this worker when the owner pid dies or becomes a zombie, also mid-job or hung after a failure (the idle
    polling of persist_kit._q_jobs sees the owner only between jobs; in that gap a worker whose owner and queue were
    gone held its GPU until SERVER_TIMEOUT_S; test T1). owner 0 = no owner: no watch."""
    if owner <= 0:
        return
    me = os.getpid()
    _reaper(
        "trap '' PIPE; "
        f"while kill -0 {owner} 2>/dev/null && kill -0 {me} 2>/dev/null; do "
        f"st=$(awk '{{print $3}}' /proc/{owner}/stat 2>/dev/null || true); "
        f'[ "$st" = "Z" ] && break; '
        f"sleep {OWNER_POLL_S}; done; "
        f"if kill -0 {me} 2>/dev/null; then "
        + _hard_exit(me, f"owner {owner} died: worker {me} hard exit (KILL)")
        + "fi"
    )


def watch_rss(max_mib: int) -> None:
    """KILL this render_clips worker if its host VmRSS exceeds max_mib MiB mid-job (protects host/pod from leaks
    such as OVERLAY_MANIFEST/USD stage accumulation while the main thread holds the GIL). max_mib <= 0 = disabled."""
    if max_mib <= 0:
        return
    me = os.getpid()
    _reaper(
        "trap '' PIPE; "
        f"while kill -0 {me} 2>/dev/null; do "
        f"kb=$(awk '/^VmRSS:/{{print $2; exit}}' /proc/{me}/status 2>/dev/null || echo 0); "
        "mib=$(( ${kb:-0} / 1024 )); "
        f'if [ "$mib" -gt {max_mib} ]; then '
        + _hard_exit(me, f">{max_mib} MiB (pid {me}) KILL", rss=True)
        + f"break; fi; sleep {OWNER_POLL_S}; done"
    )


def close_bounded(app) -> None:
    arm_kill(CLOSE_GRACE_S, "app close (outputs and end marker are already done)")
    app.close()
