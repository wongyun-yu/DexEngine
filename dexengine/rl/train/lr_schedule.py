"""Learning-rate schedule helpers for RL PPO training (pure stdlib + torch, no skrl/Isaac import).

In v0.4, when the agent YAML leaves ``learning_rate_scheduler`` unset, training defaults to :class:`CosineAfterHold`
with ``hold_frac=0.5`` and ``min_ratio=0.3`` (holding the initial LR for the first half of optimizer epochs and
decaying via cosine to 30% over the second half). Set ``DEXENGINE_LR_COSINE_HOLD_FRAC`` to ``0`` / ``off`` / ``none``
(or ``DEXENGINE_LR_MIN_RATIO=1.0``) to restore static LR.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from pathlib import Path

DEFAULT_LR_COSINE_HOLD_FRAC = 0.5
DEFAULT_LR_MIN_RATIO = 0.3
LR_SCHEDULE_RECORD = "lr_schedule.json"
_LR_SCHEDULE_OFF = frozenset({"0", "0.0", "off", "none", "false"})


class CosineAfterHold:
    """Picklable cosine LR multiplier: hold 1.0 until ``hold_steps``, then cosine decay to ``min_ratio``.

    ``step_offset`` shifts the schedule clock on iteration-preserving resumes (``resume_iteration * learning_epochs``)
    so a restarted run evaluates the exact same curve as an uninterrupted run at every global epoch step.
    """

    def __init__(self, total_steps: int, hold_steps: int, min_ratio: float, step_offset: int = 0):
        self.total_steps = int(total_steps)
        self.hold_steps = int(hold_steps)
        self.min_ratio = float(min_ratio)
        self.step_offset = max(int(step_offset), 0)

    def __call__(self, step: int) -> float:
        gstep = int(step) + self.step_offset
        if gstep <= self.hold_steps:
            return 1.0
        frac = min(max((gstep - self.hold_steps) / max(self.total_steps - self.hold_steps, 1), 0.0), 1.0)
        return self.min_ratio + (1.0 - self.min_ratio) * 0.5 * (1.0 + math.cos(math.pi * frac))


def resolve_lr_schedule(
    agent_params: Mapping,
    *,
    max_iterations: int,
    learning_epochs: int,
    resume_iteration: int = 0,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, CosineAfterHold | None, float, float]:
    """Resolve the active LR schedule mode: ``('cosine', fn, hold_f, min_r)``, ``('kl_adaptive', None, 0, 1)``, or
    ``('static', None, 0, 1)``."""
    env = os.environ if environ is None else environ
    lr_scheduler = agent_params.get("learning_rate_scheduler", None)
    raw_hold = str(env.get("DEXENGINE_LR_COSINE_HOLD_FRAC", "")).strip()
    raw_min = str(env.get("DEXENGINE_LR_MIN_RATIO", "")).strip()
    if raw_hold.lower() in _LR_SCHEDULE_OFF:
        return ("static", None, 0.0, 1.0)
    if lr_scheduler == "KLAdaptiveLR" and not raw_hold:
        return ("kl_adaptive", None, 0.0, 1.0)
    hold_f = float(raw_hold) if raw_hold else DEFAULT_LR_COSINE_HOLD_FRAC
    min_r = float(raw_min) if raw_min else DEFAULT_LR_MIN_RATIO
    if not (0.0 < hold_f < 1.0):
        raise ValueError(f"DEXENGINE_LR_COSINE_HOLD_FRAC must be in (0, 1) or 'off'/'0' (got {hold_f!r})")
    if not (0.0 < min_r <= 1.0):
        raise ValueError(f"DEXENGINE_LR_MIN_RATIO must be in (0, 1] (got {min_r!r})")
    if min_r >= 1.0:
        return ("static", None, hold_f, 1.0)
    total_ep = max(int(max_iterations) * int(learning_epochs), 1)
    hold_ep = int(total_ep * hold_f)
    step_offset = max(int(resume_iteration), 0) * int(learning_epochs)
    return ("cosine", CosineAfterHold(total_ep, hold_ep, min_r, step_offset=step_offset), hold_f, min_r)


def build_lr_schedule_record(
    *,
    mode: str,
    sched: CosineAfterHold | None,
    hold_frac: float,
    min_ratio: float,
    learning_rate: float,
    learning_epochs: int,
    max_iterations: int,
    resume_iteration: int,
) -> dict:
    """Build a JSON-serializable training record describing the resolved LR schedule."""
    base_lr = float(learning_rate)
    ri = max(int(resume_iteration), 0)
    ep = int(learning_epochs)
    mi = int(max_iterations)
    rec = {
        "mode": mode,
        "learning_rate": base_lr,
        "learning_epochs": ep,
        "max_iterations": mi,
        "resume_iteration": ri,
        "hold_frac": float(hold_frac) if mode == "cosine" else None,
        "min_ratio": float(min_ratio) if mode == "cosine" else None,
        "total_steps": sched.total_steps if sched is not None else mi * ep,
        "hold_steps": sched.hold_steps if sched is not None else None,
        "step_offset": sched.step_offset if sched is not None else ri * ep,
        "start_lr": base_lr * sched(0) if sched is not None else base_lr,
        "end_lr": base_lr * float(min_ratio) if sched is not None else base_lr,
    }
    return rec


def write_lr_schedule_record(exp_dir: str | Path, record: Mapping) -> Path:
    """Atomically write ``<exp_dir>/lr_schedule.json`` so the resolved LR schedule is persisted with the run."""
    out = Path(exp_dir) / LR_SCHEDULE_RECORD
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.writing.{os.getpid()}")
    tmp.write_text(json.dumps(dict(record), indent=2, sort_keys=True) + "\n")
    os.replace(tmp, out)
    return out
