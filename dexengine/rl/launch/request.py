"""What one RL launch is asked to do: the typed request and its reader for recorded launch environments.

A launch is one run name plus a side (right|left = one hand, both = bimanual), the robot (arm, hand), the data view
(dataset, embodiment, SEQ_DIR) and one mode:

  train   PPO training (cold start); the training entry draws nothing
  smoke   64-env 1-iteration boot check
  judge   fresh-process judge of one checkpoint (the paper's clip acceptance; `dexengine.rl.judge`)
  render  dump only: the frozen point of finished bimanual checkpoints (`render_ckpts`, read from `render_rundir`)
          for a record session (the E5 closed-loop evaluation, experiments.sim_eval)
  replay  dump only: the kinematic replay scene of each clip for the record render (scripts/stage4_record.py)
The RL launcher starts no drawing process: render, replay and the one-hand judge's FROZEN_RENDER_OUT write dumps
(DUMP_ONLY=1 or DRYRUN=1) that a record session replays (DRAW_MODES_DUMP_ONLY); started for real they die. Removed
renderer inputs (dexengine.rl.render_removed) die here too.

Campaign cells, judge sidecars and recorded launch lines store a launch as environment tokens
(`env SIDE=both GPU=0 SEQ_DIR=… DEXENGINE_ARM=… FROZEN_REPLAY_CKPT=… <entry> RUN`); `from_env` reads that form, so a
finished cell can be judged or rendered again with the exact inputs it was trained with.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping
from pathlib import Path

from dexengine.core.repo import REPO_ROOT
from dexengine.rl import render_removed as RR  # stdlib only
from dexengine.rl.cli_entry import preflight as PF  # stdlib only
from dexengine.rl.launch.recipe import RecipeError, path_of

MODES = ("train", "smoke", "judge", "render", "replay")
#: Out-name suffix per mode (logs, manifests and the run snapshot are named `<run><suffix>`); readers of the judge
#: and replay logs (judge sidecar, data recording) use these names.
OUT_SUFFIX = {"train": "", "smoke": "_smoke", "judge": "_frozenreplay", "render": "_render", "replay": "_replay"}
#: Environment keys that select a mode in a recorded launch line (one at most).
_MODE_KEYS = ("SMOKE", "FROZEN_REPLAY_CKPT", "RENDER_ONLY")

#: Non-recipe, non-DEXENGINE_* uppercase keys accepted from a launch environment or `--set KEY=VALUE`.
LAUNCH_INPUT_KEYS = frozenset(
    {
        "SIDE",
        "GPU",
        "ARM",
        "HAND",
        "SEQ_DIR",
        "EXTRA",
        "SMOKE",
        "FROZEN_REPLAY_CKPT",
        "FROZEN_REPLAY_NE",
        "FROZEN_REPLAY_EVALS_PER_CLIP",
        "FROZEN_REPLAY_ITER",
        "RENDER_ONLY",
        "RENDER_RUNDIR",
        "RENDER_OUT_DIR",
        "FROZEN_RENDER_OUT",
        "WANDB_GROUP",
        "DRYRUN",
        "DUMP_ONLY",
        "BI_NEED_MIB",
        "BI_RENDER_NEED_MIB",
        "MPS_WORKERS",
    }
)


def validate_set_key(key: str) -> None:
    """Reject unknown `--set KEY=VALUE` names (both lowercase switches and uppercase recipe/launch keys)."""
    from dexengine.rl.launch.recipe import columns
    from dexengine.rl.tasks import switches

    if not key:
        raise RecipeError("--set needs a non-empty key")
    if key != key.upper():
        if key not in switches.FIELDS:
            raise RecipeError(f"--set {key}: not a switch (fields: {', '.join(switches.FIELDS)})")
        return
    if key.startswith("DEXENGINE_"):
        return
    knobs = set().union(*columns().values())
    if key in knobs or key in LAUNCH_INPUT_KEYS:
        return
    if key.lower() in switches.FIELDS:
        raise RecipeError(f"--set {key}: switches are lowercase — use --set {key.lower()}=…")
    raise RecipeError(
        f"--set {key}: unknown launch key "
        "(not a recipe knob in configs/rl/recipe.yaml, DEXENGINE_* env, or launch input)"
    )
#: Modes whose trainer process is a training or judging entry: their dry run (DRYRUN=1) also starts each trainer
#: process once in its preflight mode (`process.preflight`). A render or replay dry run writes its dumps only.
PREFLIGHT_MODES = ("train", "smoke", "judge")
#: Modes that relaunch a finished run (its judges, the record render and the replay dumps): they take the training
#: run's switches record (--switches-from, dexengine.rl.cell_session.record_switch_args). Every mode but training.
RECORD_MODES = ("judge", "render", "replay")
#: Inputs only the judge mode consumes (the trajectory record hook of the judge loop, the frozen-render dump).
_JUDGE_ONLY_ENV = ("DEXENGINE_TRAJ_RECORD", "FROZEN_RENDER_OUT")
#: Why a drawing mode is dump-only (the error of a real launch).
DRAW_MODES_DUMP_ONLY = (
    "writes a dump for a record session only (DUMP_ONLY=1 or DRYRUN=1) — the RL launcher starts no drawing process; "
    "robot videos come only from the record render: scripts/stage4_record.py"
)


#: Default intra-GPU CUDA MPS worker count for eligible single-GPU training launches (1-bundle Split & Merge:
#: `2 × NE//2 = NE` on 1 GPU). Non-train modes and multi-GPU launches default to 1; pass `MPS_WORKERS=1` to opt out.
DEFAULT_TRAIN_MPS_WORKERS = 2


@dataclasses.dataclass
class Request:
    """One launch. `overrides` are recipe knobs (configs/rl/recipe.yaml keys); `env` holds the caller's DEXENGINE_*
    environment, which the trainer process inherits unchanged (data root, clip list, record hooks, ablation
    switches)."""

    run: str
    side: str
    arm: str
    hand: str
    dataset: str
    embodiment: str
    seq_dir: str
    gpu: str = "0"
    mode: str = "train"
    extra: str | None = None  # trainer flags; None = "--arm <arm> --hand <hand>"
    overrides: dict = dataclasses.field(default_factory=dict)
    env: dict = dataclasses.field(default_factory=dict)
    ckpt: str = ""  # judge: checkpoint path ("none" = policy-free PARK probe)
    judge_ne: str = ""  # judge: env count (default = the recipe NE)
    judge_epc: str = ""  # judge: evaluations per clip
    judge_iter: str = ""  # judge: PPO iteration of the checkpoint (label of the judge record)
    render_ckpts: tuple = ()  # render: checkpoint file names under <render_rundir>/checkpoints
    render_rundir: str = ""  # render: finished run folder (default logs/skrl/<train dir>/<run>)
    render_out_dir: str = ""  # render/replay dump: output folder override
    frozen_render_out: str = ""  # one-hand judge dump: the record session's output folder at the frozen point
    wandb_group: str = ""
    dry_run: bool = False  # write the trainer argv + env dumps instead of launching (DRYRUN=1 or DUMP_ONLY=1)
    preflight: bool = False  # the dry run starts each trainer in preflight mode (DRYRUN=1 · PREFLIGHT_MODES)
    need_mib: int | None = None  # free GPU memory to wait for before a launch (None = mode default)
    mps_workers: int | None = None  # None -> DEFAULT_TRAIN_MPS_WORKERS for single-GPU train, else 1
    mps_workers_explicit: bool = False  # True when caller explicitly passed MPS_WORKERS / --mps-workers
    mps_workers_resolved: bool = False  # True once live VRAM / manifest W selection is locked for this run
    switches_from: str = ""  # judge/render/replay (a relaunch of a finished run): the training run's switches record
    root: Path = REPO_ROOT  # code tree the trainer runs from (its logs/ and overfit/ live here)

    def __post_init__(self):
        self.root = Path(self.root)
        if self.mode not in MODES:
            raise RecipeError(f"mode must be one of {MODES} (got {self.mode!r})")
        self.path = path_of(self.side)
        for k in ("run", "arm", "hand", "dataset", "embodiment"):
            if not getattr(self, k):
                raise RecipeError(f"{k} is required (no default)")
        if not self.seq_dir:
            raise RecipeError("seq_dir (SEQ_DIR) is required (no default)")
        if self.mps_workers is None:
            self.mps_workers = DEFAULT_TRAIN_MPS_WORKERS if (self.mode == "train" and "," not in self.gpu) else 1
        else:
            self.mps_workers_explicit = True
        self._check_mode_inputs()
        self._check_gpu_mode()

    def _check_gpu_mode(self):
        from dexengine.rl.launch import mps as _mps  # noqa: PLC0415

        if _mps.GPU_MODE_ENV in self.env:
            _mps.gpu_mode_from_env(self.env)

    def _check_mode_inputs(self):
        """Inputs that only one mode (judge / render / one-hand judge) reads must not reach another mode."""
        if self.mode == "judge" and not self.ckpt:
            raise RecipeError("judge mode needs a checkpoint (FROZEN_REPLAY_CKPT)")
        if self.mode == "render" and self.path != "bi":
            raise RecipeError("render mode is bimanual only (one-hand judged rollouts render with frozen_render_out)")
        if self.mode == "render" and not self.render_ckpts:
            raise RecipeError("render mode needs checkpoint names (RENDER_ONLY=<agent_N.pt …>)")
        if self.switches_from and self.mode not in RECORD_MODES:
            raise RecipeError(
                f"switches_from (--switches-from) is an input of a relaunch of a finished run {RECORD_MODES}: the "
                f"training run's switches (mode {self.mode!r})"
            )
        if self.render_rundir and self.mode != "render":
            raise RecipeError("render_rundir (RENDER_RUNDIR) is only read by the render mode")
        if self.frozen_render_out and (self.path != "uni" or self.mode != "judge"):
            raise RecipeError("frozen_render_out is a one-hand judge input (bimanual renders use the render mode)")
        if self.mode != "judge":
            given = [k for k in _JUDGE_ONLY_ENV if self.env.get(k)]
            if given:
                raise RecipeError(f"{given} are judge-mode inputs (FROZEN_REPLAY_CKPT); this launch is {self.mode}")
        if (self.mode in ("render", "replay") or self.frozen_render_out) and not self.dry_run:
            what = "FROZEN_RENDER_OUT" if self.frozen_render_out else f"RENDER_ONLY ({self.mode} mode)"
            raise RecipeError(f"{what} {DRAW_MODES_DUMP_ONLY}")
        if self.mps_workers < 1:
            raise RecipeError(f"MPS_WORKERS must be >= 1 (got {self.mps_workers!r})")
        if self.mps_workers > 1:
            if self.mode != "train":
                raise RecipeError(f"MPS_WORKERS={self.mps_workers} is training-only (this launch is {self.mode})")
            if "," in self.gpu:
                raise RecipeError(f"MPS_WORKERS={self.mps_workers} requires a single GPU (got GPU={self.gpu!r})")
        if err := RR.env_error(self.env):
            raise RecipeError(err)

    @property
    def run_tree(self) -> Path:
        """The run tree of this launch's trainer — where its logs, run folders, roster record and default videos go:
        paths.run_root_of(its data root, root). The trainer inherits `env`, not this process's DEXENGINE_* variables
        (process.child_environ), so its data root is env DEXENGINE_MAIN_ROOT, else the layout file's data_root, else
        the code tree — dexengine.core.layout.data_root's rule applied to that environment."""
        from dexengine.core import paths as P
        from dexengine.core.layout import roots as LR

        dr = self.env.get(LR.DATA_ROOT_ENV) or LR.layout_config().data_root or str(self.root)
        return P.run_root_of(Path(dr).resolve(), self.root)

    @property
    def out(self) -> str:
        """Output name of this launch: the run name, plus the mode suffix for every mode but training."""
        return self.run + OUT_SUFFIX[self.mode]


def from_env(run: str, environ: Mapping[str, str] | None = None, **fields) -> Request:
    """Request from a recorded launch environment (`env K=V … <entry> RUN`); `fields` override what it says.

    Recipe knobs (any key of configs/rl/recipe.yaml, e.g. NE, LAGW, KL_THRESH) become overrides; DEXENGINE_* keys
    pass to the trainer. A switch (`dexengine.rl.tasks.switches`) is given by its field name (`--set arm_ff=0`) or,
    in a recorded launch environment, by its old environment name (`DEXENGINE_ARM_FF=0`); both forms with different
    values fail."""
    environ = dict(os.environ if environ is None else environ)
    from dexengine.rl.launch.recipe import columns
    from dexengine.rl.tasks import switches

    for field in [k for k in environ if k in switches.ENV_NAME]:
        name, val = switches.ENV_NAME[field], environ.pop(field)
        if environ.get(name, val) != val:
            raise RecipeError(f"switch {field}={val!r} and {name}={environ[name]!r} disagree (give one)")
        environ[name] = val
    knobs = set().union(*columns().values())
    modes = [k for k in _MODE_KEYS if environ.get(k) and not (k == "SMOKE" and environ[k] == "0")]
    if len(modes) > 1:
        raise RecipeError(f"one mode per launch, got {modes} (SMOKE · FROZEN_REPLAY_CKPT · RENDER_ONLY)")
    return _request_from_environ(run, environ, fields, knobs)


def _dry_inputs(environ, mode: str) -> tuple[bool, bool]:
    """(dry run, preflight) of a launch. DRYRUN=1 checks a launch without starting it: the dumps, and for a training
    or judging mode the preflight of each trainer process. DUMP_ONLY=1 writes the dumps only (data recording replays
    them in its own sessions). Both at once, or a DUMP_ONLY value other than 0|1, fail."""
    check, dump = environ.get("DRYRUN", "0") == "1", environ.get("DUMP_ONLY", "0")
    if dump not in ("0", "1"):
        raise RecipeError(f"DUMP_ONLY={dump!r} — only 0|1")
    if check and dump == "1":
        raise RecipeError("DRYRUN=1 (dumps + preflight) and DUMP_ONLY=1 (dumps only) — give one")
    return check or dump == "1", check and mode in PREFLIGHT_MODES


def _request_from_environ(run, environ, fields, knobs):
    """Reject retired shell-launcher inputs, then build the Request from the environment (mode, sides, GPU)."""
    # Inputs of the old shell launcher that no caller sets any more: dying beats being silently ignored.
    for k in (
        "DO_SMOKE",
        "PROBE",
        "EVAL_CKPT",
        "TRAIN_EXTRA",
        "FORCE_TRAIN",
        "RENDER",
        "SEQ0",
        "NOEVAL",
        "RES",
        "CRF",
        "VPRESET",
        "QUALITY",
        "DO_VIDEO",
    ):
        if environ.get(k) and environ.get(k) != "0":
            raise RecipeError(f"{k} is not a launch input (removed); see scripts/stage3_rl.py --help")
    if err := RR.env_error(environ):  # removed renderer inputs (launch keys and trainer env alike)
        raise RecipeError(err)
    if PF.ENV in environ:  # a real launch carrying it would end its trainer before Kit with rc 0
        raise RecipeError(f"{PF.ENV} is not a launch input: the dry run (DRYRUN=1) sets it on its preflight process")
    mode = "train"
    if environ.get("SMOKE") == "1":
        mode = "smoke"
    elif environ.get("FROZEN_REPLAY_CKPT"):
        mode = "judge"
    elif environ.get("RENDER_ONLY") == "replay":
        mode = "replay"
    elif environ.get("RENDER_ONLY"):
        mode = "render"
    kw = {
        "run": run,
        "side": environ.get("SIDE", ""),
        "gpu": environ.get("GPU", ""),
        "arm": environ.get("ARM") or environ.get("DEXENGINE_ARM", ""),
        "hand": environ.get("HAND") or environ.get("DEXENGINE_HAND", ""),
        "dataset": environ.get("DEXENGINE_DATASET", ""),
        "embodiment": environ.get("DEXENGINE_EMBODIMENT", ""),
        "seq_dir": environ.get("SEQ_DIR", ""),
        "mode": mode,
        "extra": environ.get("EXTRA"),
        "overrides": {k: v for k, v in environ.items() if k in knobs and not k.startswith("DEXENGINE_")},
        "env": {k: v for k, v in environ.items() if k.startswith("DEXENGINE_")},
        "ckpt": environ.get("FROZEN_REPLAY_CKPT", ""),
        "judge_ne": environ.get("FROZEN_REPLAY_NE", ""),
        "judge_epc": environ.get("FROZEN_REPLAY_EVALS_PER_CLIP", ""),
        "judge_iter": environ.get("FROZEN_REPLAY_ITER", ""),
        "render_ckpts": tuple(environ.get("RENDER_ONLY", "").split()) if mode == "render" else (),
        "render_rundir": environ.get("RENDER_RUNDIR", ""),
        "render_out_dir": environ.get("RENDER_OUT_DIR", ""),
        "frozen_render_out": environ.get("FROZEN_RENDER_OUT", ""),
        "wandb_group": environ.get("WANDB_GROUP", ""),
    }
    kw["dry_run"], kw["preflight"] = _dry_inputs(environ, mode)
    need = environ.get("BI_RENDER_NEED_MIB" if mode in ("render", "replay") else "BI_NEED_MIB")
    if need:
        kw["need_mib"] = int(need)
    if mps_w := environ.get("MPS_WORKERS", "").strip():
        try:
            kw["mps_workers"] = int(mps_w)
        except ValueError:
            raise RecipeError(f"MPS_WORKERS must be an integer >= 1 (got {mps_w!r})") from None
    kw.update(fields)
    if not kw["gpu"]:
        raise RecipeError("GPU is required (GPU=<index>)")
    return Request(**kw)
