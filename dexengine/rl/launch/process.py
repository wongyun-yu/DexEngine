"""Start one trainer process (Isaac Lab) — or, in a dry run, write its argv and trainer environment instead.

The trainer runs as `<IsaacLab>/isaaclab.sh -p dexengine/rl/cli.py …` from the code tree, with the Isaac Lab
virtualenv active and the tree first on PYTHONPATH. The plan's and the call's values for the RL switches
(`dexengine.rl.tasks.switches`) go into one switches file next to the process log, written when the process starts (dry
runs included); the process gets its path in DEXENGINE_RL_SWITCHES. Its other DEXENGINE_* environment is exactly the
plan's plus the call's (the caller's other DEXENGINE_* variables are part of the plan). A dry-run dump is one argv
token per line followed by `ENV::KEY=VALUE` lines (sorted); data recording replays these dumps. The dry run of a
training or judging launch (`Request.preflight`) also starts each trainer process once in its preflight mode
(`preflight`: the pre-Kit checks and the scene-input checks of the env build, on the CPU, no Kit) and fails when that
process fails; the preflight process never outlives the launcher.
Every finished process's log is read for PhysX GPU buffer overflow lines (a buffer too small for that frame: its extra
contacts are dropped, which is unphysical): the count prints as `[PHYSX_OVERFLOW]` and a count > 0 makes the process's
result PHYSX_OVERFLOW_RC whatever the trainer's own rc (train, judge, render and replay all start here).
The process's GPU is the call's ``gpu`` (``GPU`` / ``--gpu``, required) and reaches it as CUDA_VISIBLE_DEVICES; a
CUDA_VISIBLE_DEVICES already set in the launcher's environment must name the same GPU (:func:`gpu_bind`).
"""

from __future__ import annotations

import ctypes
import dataclasses
import os
import re
import signal
import subprocess
import time
from collections import Counter
from pathlib import Path

from dexengine.rl.cli_entry import preflight as PF  # stdlib only
from dexengine.rl.launch.argv import Call, trainer_args
from dexengine.rl.launch.plan import Plan
from dexengine.rl.launch.recipe import RecipeError
from dexengine.rl.tasks import switches

#: Threads of the trainer's CPU math libraries.
CPU_THREADS = "8"
#: PhysX's lines for a GPU buffer that was too small in a frame (contacts or interactions dropped); group = the buffer.
PHYSX_OVERFLOW_RE = re.compile(
    r"(?:PhysX error: (\S+) buffer overflow detected|needs to increase PxGpuDynamicsMemoryConfig::(\S+))"
)
#: Result of a process whose log holds a PhysX overflow line: the run is invalid (dropped contacts).
PHYSX_OVERFLOW_RC = 13
PHYSX_OVERFLOW_MARK = "[PHYSX_OVERFLOW]"
#: Seconds the preflight process of a dry run may take (CPU; its extra-slot plan reads every clip of the run, about
#: 2 s per clip on a 24-clip bimanual cell). It also ends with the launcher, whatever the launcher's own limit.
PREFLIGHT_TIMEOUT_S = 600
#: prctl option of linux/prctl.h: the signal the kernel sends a process when its parent dies.
PR_SET_PDEATHSIG = 1
#: Result of a preflight process that did not end within PREFLIGHT_TIMEOUT_S (the value coreutils timeout uses).
PREFLIGHT_TIMEOUT_RC = 124


def physx_overflow(log: Path) -> Counter:
    """PhysX GPU buffer overflow lines of a log, by buffer (empty Counter when none or no log)."""
    p = Path(log)
    if not p.is_file():
        return Counter()
    with open(p, errors="replace") as f:
        return Counter(m.group(1) or m.group(2) for ln in f if (m := PHYSX_OVERFLOW_RE.search(ln)))


def overflow_verdict(log: Path, rc: int) -> int:
    """The process result after the overflow check (module doc): prints the marker; rc, or PHYSX_OVERFLOW_RC."""
    n = physx_overflow(log)
    print(
        f"{PHYSX_OVERFLOW_MARK} {sum(n.values())} lines {dict(n)} · {Path(log).name}"
        + (" · run INVALID (contacts dropped)" if n else ""),
        flush=True,
    )
    return PHYSX_OVERFLOW_RC if n else rc


@dataclasses.dataclass
class Launch:
    """A resolved trainer process: argv (argv[0] = dexengine/rl/cli.py), its DEXENGINE_* environment, the other
    environment it needs, the log file it writes, and its switches with the fields the launch gave."""

    argv: list
    env: dict
    process_env: dict
    log: Path
    switches: switches.RLSwitches = dataclasses.field(default_factory=switches.RLSwitches)
    given: frozenset = frozenset()
    preflight: bool = False  # a dry run starts this process once in its preflight mode (Request.preflight)
    mps_workers: int = 1  # >1 = intra-GPU CUDA MPS split-and-merge workers (dexengine.rl.launch.mps)
    mps_workers_explicit: bool = False  # True when caller explicitly set MPS_WORKERS (no silent fallback)
    mps_workers_resolved: bool = False  # True once live GPU VRAM auto-selection has run for this launch

    def write_switches(self) -> Path:
        """Write the switches file this process reads (the path in its DEXENGINE_RL_SWITCHES)."""
        return switches.write(self.env[switches.SWITCHES_ENV], self.switches, self.given)

    def dump(self) -> str:
        """Dry-run dump text (argv lines, then ENV:: lines)."""
        return "".join(a + "\n" for a in self.argv) + "".join(f"ENV::{k}={v}\n" for k, v in sorted(self.env.items()))


def load_dump(path) -> tuple[list[str], dict]:
    """(argv, DEXENGINE_* env) of a dry-run dump."""
    argv, env = [], {}
    for ln in Path(path).read_text().splitlines():
        if ln.startswith("ENV::"):
            k, _, v = ln[5:].partition("=")
            env[k] = v
        elif ln.strip():
            argv.append(ln)
    return argv, env


def isaaclab_dir(root: Path) -> Path:
    """Isaac Lab checkout: ISAACLAB_DIR, else a sibling `IsaacLab` of the code tree, the data root or the git
    common directory (the first that holds env_isaaclab/bin/python)."""
    if os.environ.get("ISAACLAB_DIR"):
        return Path(os.environ["ISAACLAB_DIR"])
    cands = [Path(root) / ".." / "IsaacLab", Path("..") / "IsaacLab"]
    if os.environ.get("DEXENGINE_MAIN_ROOT"):
        cands.append(Path(os.environ["DEXENGINE_MAIN_ROOT"]) / ".." / "IsaacLab")
    r = subprocess.run(["git", "-C", str(root), "rev-parse", "--git-common-dir"], capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip():
        cands.append((Path(root) / r.stdout.strip()).resolve().parent / ".." / "IsaacLab")
    for c in cands:
        if os.access(c / "env_isaaclab" / "bin" / "python", os.X_OK):
            return c.resolve()
    raise RecipeError(
        "Isaac Lab not found — set ISAACLAB_DIR=<Isaac Lab checkout>. Expected layout: "
        "isaaclab.sh (Lab 2.3) or VERSION (Lab 3.1) and an executable $ISAACLAB_DIR/env_isaaclab/bin/python (the "
        "Isaac Lab venv). Unset, only a sibling ../IsaacLab is searched (of the code tree, the cwd, "
        f"the data root, the main checkout; looked at {[str(c) for c in cands]})"
    )


def switches_path(log: Path) -> Path:
    """The switches file of the process that writes `log`."""
    return log.with_name(f"{log.stem}.switches.json")


def from_record(plan: Plan, call: Call, texts: dict) -> tuple:
    """Switches of a judge, render or replay process over the training run's record: the record's values, then the call's
    context switches (render look). A switch the caller gives explicitly must equal the record's value; launch values
    from the recipe that differ are reported (the record wins: the checkpoint was trained under it)."""
    path = plan.req.switches_from
    base, given = switches.read(path)
    caller = {k: v for k, v in plan.req.env.items() if k in switches.FIELD_OF}
    of = switches.FIELD_OF
    bad = [
        f"{k}={v!r} (training: {switches.render(of[k], getattr(base, of[k]))!r})"
        for k, v in caller.items()
        if not switches.same(of[k], v, getattr(base, of[k]))
    ]
    if bad:
        raise RecipeError(
            f"{bad} differ from the training run's switches {path}: a checkpoint is judged under the "
            "switches it was trained with"
        )
    ctx = {k: texts[k] for k in call.context_switches if k in texts}
    differ = sorted(
        k
        for k, v in texts.items()
        if k not in ctx and not switches.same(switches.FIELD_OF[k], v, getattr(base, switches.FIELD_OF[k]))
    )
    print(
        f"[launch] switches of {call.exp}: training record {path} + context {sorted(ctx) or '-'}"
        + (f" · the record wins over the launch values of {differ}" if differ else ""),
        flush=True,
    )
    changes = {switches.FIELD_OF[k]: v for k, v in ctx.items()}
    return switches.build(changes, base), given | set(changes)


def gpu_bind(gpu: str, environ=None) -> str:
    """The CUDA_VISIBLE_DEVICES of a trainer process: the call's ``gpu``. A non-empty CUDA_VISIBLE_DEVICES in the
    launcher's own environment is a second statement of the GPU; when it names another GPU the launch dies here,
    before any process starts (overwriting it silently could put several 'per-GPU' runs on one GPU). An empty one
    names no GPU (the test suite hides GPUs that way), so the call's value is used. Prints
    ``[GPU_BIND] visible=<v> gpu=<g> source=<flag|env+flag>``."""
    environ = os.environ if environ is None else environ
    outer = environ.get("CUDA_VISIBLE_DEVICES", "")
    if outer and outer != gpu:
        raise RecipeError(
            f"CUDA_VISIBLE_DEVICES={outer} in the launcher's environment and GPU={gpu} name different GPUs — "
            "give one GPU, the same in both (or unset CUDA_VISIBLE_DEVICES)"
        )
    print(f"[GPU_BIND] visible={gpu} gpu={gpu} source={'env+flag' if outer else 'flag'}", flush=True)
    return gpu


def resolve_call(plan: Plan, call: Call, log_dir: Path) -> Launch:
    """The trainer process of one call: switch values (old environment names in the plan and the call) go to its
    switches file, the rest of the DEXENGINE_* values to its environment."""
    visible = gpu_bind(call.gpu)  # first: a launch that names two GPUs dies before anything is written
    from dexengine.core import desk as DK
    from dexengine.rl import app as TK

    env = {**plan.env, **call.env}
    given = [k for k in (TK.ENTRY_ENV, *TK.REMOVED) if k in env]
    if given:
        raise RecipeError(
            f"{given}: the launch mode names the entry and its kit (dexengine.rl.app) — a caller cannot set it"
        )
    if gone := [k for k in DK.REMOVED_DESK_ENV if k in env]:
        raise RecipeError(f"{gone} removed — one desk (Willow from the look mirror) for every scene")
    if call.entry not in TK.ENTRIES:
        raise RecipeError(f"call {call.exp}: entry {call.entry!r} not one of {TK.ENTRIES}")
    env[TK.ENTRY_ENV] = call.entry
    texts = {k: env.pop(k) for k in list(env) if k in switches.FIELD_OF or k in switches.SR.ENV}
    try:
        switches.SR.die_on_env(texts, switches.SwitchError, switches.MARK)  # a removed switch given on dies
        texts = {k: v for k, v in texts.items() if k in switches.FIELD_OF}
        if plan.req.switches_from:
            sw, given = from_record(plan, call, texts)
        else:
            sw, given = switches.from_env_names(texts)
    except switches.SwitchError as e:
        raise RecipeError(str(e)) from None
    log = log_dir / call.log_name
    env[switches.SWITCHES_ENV] = str(switches_path(log))
    argv = trainer_args(call, plan.values, plan.req.dataset)
    mps_w = call.mps_workers
    mps_explicit = bool(getattr(plan.req, "mps_workers_explicit", False))
    if mps_w > 1:
        from dexengine.rl.launch import mps as _mps  # noqa: PLC0415

        try:
            _mps.worker_argv(argv, mps_w, 0)  # validate NE divisibility at resolve time
        except RecipeError:
            if mps_explicit:
                raise
            print(f"{_mps.MARK} default MPS_WORKERS={mps_w} skipped (NE={call.ne}) -> single process", flush=True)
            mps_w = 1
    return Launch(
        argv=argv,
        env=env,
        process_env={"CUDA_VISIBLE_DEVICES": visible, **call.process_env},
        log=log,
        switches=sw,
        given=given,
        preflight=plan.req.preflight,
        mps_workers=mps_w,
        mps_workers_explicit=mps_explicit,
        mps_workers_resolved=bool(getattr(plan.req, "mps_workers_resolved", False)),
    )


#: Single owner of Stage 3 RL memory-hardening defaults (imported by ``mps``, ``gpu_recipe``, ``cluster.runner``).
#: In-process Inductor compile avoids 24–32 persistent forked compile_worker copies (~28–57 GiB RSS savings on
#: multi-worker/multi-bundle hosts & pods) with zero steady-state speedup loss; glibc arena/mmap tuning cuts
#: multi-thread heap fragmentation after USD/PhysX scene builds (~0.3–1.2 GiB RSS). Explicit caller env wins.
RL_MEMORY_ENV_DEFAULTS: dict[str, str] = {
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
    "MALLOC_ARENA_MAX": "2",
    "MALLOC_MMAP_THRESHOLD_": "131072",
}


def child_environ(launch: Launch, root: Path) -> dict:
    """Full environment of a trainer process."""
    lab = isaaclab_dir(root)
    venv = lab / "env_isaaclab"
    base = {k: v for k, v in os.environ.items() if not k.startswith("DEXENGINE_") and k != "PYTHONHOME"}
    if not base.get("TERM") or base.get("TERM") == "dumb":
        base["TERM"] = "xterm"  # isaaclab.sh calls `tabs -4`, which fails under TERM=dumb
    pp = os.environ.get("PYTHONPATH", "")
    base.update(
        PYTHONUNBUFFERED="1",
        PYTHONFAULTHANDLER="1",
        OMP_NUM_THREADS=CPU_THREADS,
        MKL_NUM_THREADS=CPU_THREADS,
        OMNI_KIT_ACCEPT_EULA="YES",
        VIRTUAL_ENV=str(venv),
        PATH=f"{venv / 'bin'}:{os.environ.get('PATH', '')}",
        PYTHONPATH=str(root) + (f":{pp}" if pp else ""),
        ISAACLAB_DIR=str(lab),
    )
    for k, v in RL_MEMORY_ENV_DEFAULTS.items():
        base.setdefault(k, v)
    env = {**base, **launch.env, **launch.process_env}
    from dexengine.rl.launch import cpu_affinity as _ca  # noqa: PLC0415
    from dexengine.rl.launch import mps as _mps  # noqa: PLC0415

    raw_budget = os.environ.get(_ca.CPU_BUDGET_ENV, "").strip()
    if raw_budget.isdigit() and int(raw_budget) >= 1 and _ca.rl_threads_enabled(os.environ):
        env.update(_ca.rl_worker_threads(int(raw_budget), workers=1, slots=_mps.gpu_slots_from_env()))
    if os.environ.get(_mps.PINNED_GPU_ENV, "").strip() and env.get("CUDA_VISIBLE_DEVICES", ""):
        # the process is a client of a shared MPS daemon that shows one GPU as device 0 (the cluster runner's)
        env["CUDA_VISIBLE_DEVICES"] = _mps.client_visible_devices(env["CUDA_VISIBLE_DEVICES"])
    return env


def launcher_args(lab: Path) -> list[str]:
    """Lab 3.1 uses its Python entry point directly."""
    script = lab / "isaaclab.sh"
    if not script.exists() and (lab / "VERSION").is_file() and (lab / "VERSION").read_text().startswith("3.1."):
        return [str(lab / "env_isaaclab/bin/python")]
    return [str(script), "-p"]


def start(launch: Launch, root: Path, dry_run: bool) -> int:
    """Run the trainer to completion (stdout and stderr into its log) and return its exit code; a dry run writes
    the dump into the log and returns the result of the process's preflight (`preflight`), or 0 when the launch asks
    for none (`Launch.preflight`)."""
    launch.log.parent.mkdir(parents=True, exist_ok=True)
    launch.write_switches()
    if dry_run:
        launch.log.write_text(launch.dump())
        return preflight(launch, root) if launch.preflight else 0
    if launch.mps_workers > 1:
        import shutil as _shutil  # noqa: PLC0415

        from dexengine.rl.launch import mps as _mps  # noqa: PLC0415

        mps_pipe = os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "").strip()
        has_mps = bool((mps_pipe and Path(mps_pipe, "control").exists()) or _shutil.which("nvidia-cuda-mps-control"))
        if has_mps or launch.mps_workers_explicit:
            return _mps.start_mps_workers(launch, root)
        print(
            f"{_mps.MARK} nvidia-cuda-mps-control not in PATH — default MPS_WORKERS={launch.mps_workers} "
            "falling back to single process",
            flush=True,
        )
    from dexengine.rl.launch import cpu_affinity as _ca  # noqa: PLC0415

    gpu = launch.process_env.get("CUDA_VISIBLE_DEVICES", "")
    aff = _ca.resolve_gpu_affinity(gpu)
    preexec = None
    if aff:
        cpus, src = aff
        print(f"{_ca.MARK} GPU{gpu} pinned to CPUs {_ca.format_cpulist(cpus)} ({len(cpus)} cores, {src})", flush=True)
        preexec = lambda: _ca.apply_affinity(cpus)  # noqa: E731
    cmd = [*launcher_args(isaaclab_dir(root)), *launch.argv]
    print(f"[launch {time.strftime('%T')}] {launch.argv[0]} exp -> {launch.log}", flush=True)
    kw = {"preexec_fn": preexec} if preexec is not None else {}
    with open(launch.log, "wb") as f:
        rc = subprocess.run(
            cmd, cwd=root, env=child_environ(launch, root), stdout=f, stderr=subprocess.STDOUT, **kw
        ).returncode
    print(f"  rc={rc}", flush=True)
    return overflow_verdict(launch.log, rc)


def preflight_log(log: Path) -> Path:
    """The output file of the preflight process of the trainer process that writes `log`."""
    return log.with_name(f"{log.stem}.preflight.log")


def wrapper_python(env: dict) -> str:
    """The interpreter `isaaclab.sh -p` runs (its extract_python_exe): the active conda env's, else VIRTUAL_ENV's."""
    return str(Path(env.get("CONDA_PREFIX") or env["VIRTUAL_ENV"]) / "bin" / "python")


def _die_with_parent(parent: int):
    """preexec of the preflight process: the kernel kills it when the launcher dies (prctl PR_SET_PDEATHSIG), and
    it ends at once when the launcher is already gone."""

    def arm() -> None:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG)")
        if os.getppid() != parent:
            os._exit(1)

    return arm


def _child_preexec(parent: int, cpus: list[int] | None = None):
    """Compose parent-death SIGKILL with optional GPU-local CPU affinity pinning (imports resolved before fork)."""
    die = _die_with_parent(parent)
    if not cpus:
        return die
    from dexengine.rl.launch import cpu_affinity as _ca  # noqa: PLC0415

    apply_fn = _ca.apply_affinity
    target = list(cpus)

    def arm() -> None:
        die()
        apply_fn(target)

    return arm


def preflight(launch: Launch, root: Path) -> int:
    """Dry run: start the trainer process with DEXENGINE_PREFLIGHT_ONLY=1, so it runs its pre-Kit checks and the
    scene-input checks of the env build and ends without Kit (`dexengine.rl.cli_entry.preflight`). Same argv,
    environment and code tree as `start`; the interpreter is the one `isaaclab.sh -p` runs, started directly so that
    the process is this launcher's child and dies with it (`_die_with_parent`: no preflight outlives a launcher killed
    by its own time limit). CPU only (no CUDA device, one math thread). Its output goes to `preflight_log` beside the
    dump, which stays the replayable argv + env. Result 0 only with rc 0 and the PASS line; a process past
    PREFLIGHT_TIMEOUT_S is killed with its process group and fails."""
    out = preflight_log(launch.log)
    lab = isaaclab_dir(root)
    one = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    env = {**child_environ(launch, root), **one, "CUDA_VISIBLE_DEVICES": "", "ISAACLAB_PATH": str(lab), PF.ENV: "1"}
    launcher = launcher_args(lab)
    python = launcher[0] if len(launcher) == 1 else wrapper_python(env)
    cmd = [python, *launch.argv]
    with open(out, "wb") as f:
        p = subprocess.Popen(
            cmd,
            cwd=root,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            preexec_fn=_die_with_parent(os.getpid()),
        )
        try:
            rc, late = p.wait(timeout=PREFLIGHT_TIMEOUT_S), False
        except subprocess.TimeoutExpired:
            rc, late = PREFLIGHT_TIMEOUT_RC, True
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
    text = out.read_text(errors="replace")
    ok = rc == 0 and PF.PASS in text
    why = "" if ok else f" · {_last_line(text, late)}"
    print(f"{PF.MARK} {'PASS' if ok else 'FAIL'} rc={rc} · {launch.argv[0]} · {out}{why}", flush=True)
    return 0 if ok else (rc or 1)


def _last_line(text: str, late: bool) -> str:
    """The line a failed preflight ends with (the error), or why there is none."""
    if late:
        return f"no end within {PREFLIGHT_TIMEOUT_S} s"
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return lines[-1][:600] if lines else "no output"


def dry_done(rc: int, what: str, preflight: bool) -> int:
    """Print the line a dry run of `what` ends with (whether its trainer processes passed a preflight) and return rc."""
    if rc == 0:
        done = "argv dump written, preflight passed" if preflight else "argv dump written"
        print(f"[launch] {what} dry run: {done}, nothing launched", flush=True)
    else:
        print(f"[launch] {what} dry run failed rc={rc}", flush=True)
    return rc


def wait_gpu(gpu: str, need_mib: int, max_wait_s: int = 600) -> tuple[int, int] | None:
    """Wait until the first GPU of `gpu` has `need_mib` free (exit 6 after `max_wait_s`).

    Returns ``(total_mib, free_mib)`` from the final ``nvidia-smi`` query (reused by MPS worker auto-selection so
    VRAM-based ``W=2``/``4`` adds zero extra latency), or ``None`` if ``nvidia-smi`` failed.
    """
    g, waited, free = gpu.split(",")[0], 0, None
    while waited < max_wait_s:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits", "-i", g],
            capture_output=True,
            text=True,
        )
        if r.returncode or not r.stdout.strip():
            print("[launch] nvidia-smi failed — not waiting for GPU memory", flush=True)
            return None
        total, used = (int(x) for x in r.stdout.split(",")[:2])
        free = total - used
        if free >= need_mib:
            if waited:
                print(f"[launch] GPU{g} {free} MiB free after {waited}s", flush=True)
            return total, free
        if waited == 0:
            print(f"[launch] GPU{g} has {free} MiB < {need_mib} MiB free — waiting for the previous job", flush=True)
        time.sleep(10)
        waited += 10
    print(
        f"[launch] GPU{g} did not free {need_mib} MiB within {max_wait_s}s ({free} MiB free) — not launching",
        flush=True,
    )
    raise SystemExit(6)
