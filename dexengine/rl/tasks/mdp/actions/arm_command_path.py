"""The identified arm's plant file and its command path, with no array library of their own.

Two callers run the command path: the arm plant (``arm_plant.py``: torch, batched over environments, once per physics
step) and stage 2's retiming (``dexengine.placement.retime.arm_path``: NumPy, one clip, in a process that never loads
torch). Both run this one class; the caller hands in the five array operations it needs (``Ops``). The plant file
(``configs/rl/arm_plant_<arm>.yaml``) is read and checked here for the same reason: stage 2 reads the same values
through the same check.

Command path, per physics step and arm: the command present at the start of the step enters a bridge that hands the
latest command over every ``hold_period_s`` (a command must be ``min_age_s`` old); the robot sees it ``delay_s`` later,
and its reference heads for each target so as to arrive ``arrival_time_s`` after it under an acceleration limit
(TICK_S steps inside the physics step). The clocks are shared by all environments.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import yaml

from dexengine.core.repo import CONFIGS_DIR
from dexengine.rl.tasks import env_flags

MARK = "[ARM_PLANT]"
#: Values of the switch ``arm_plant`` (here, with the config, so the launcher reads them without the plant module).
IDEAL, REAL_IMPEDANCE = "ideal", "real_impedance"
PROFILE_SWITCH = "DEXENGINE_PLANT_PROFILE"
N_JOINTS = 7
TICK_S = 0.001  # step of the reference generator inside a physics step
PER_JOINT = ("kp", "d_scale", "armature", "coulomb", "static_ratio", "viscous", "gravity_scale", "bias")


def plant_dir(profile: str | None = None, *, base_dir: Path | None = None) -> Path:
    """Resolve plant YAML directory for ``profile`` (``''``/``'default'``/``'public'`` -> ``configs/rl/``;
    ``'vendor'`` -> ``configs/rl/vendor_plants/``)."""
    raw = (env_flags.get(PROFILE_SWITCH) if profile is None else profile) or ""
    p = raw.strip().lower()
    root = (CONFIGS_DIR if base_dir is None else Path(base_dir)) / "rl"
    if p in ("", "default", "public"):
        return root
    if p == "vendor":
        return root / "vendor_plants"
    raise ValueError(f"{MARK} {PROFILE_SWITCH}={raw!r}: '' (default) | 'public' | 'vendor'")


def config_path(arm: str, profile: str | None = None) -> Path:
    return plant_dir(profile, base_dir=CONFIGS_DIR) / f"arm_plant_{arm}.yaml"


def hand_matches(cfg: dict, hand: str) -> bool:
    """Whether ``hand`` is accepted by ``cfg['identified_with_hand']`` (single hand id, list of ids, or ``'any'``)."""
    if not hand:
        return False
    spec = cfg["identified_with_hand"]
    if isinstance(spec, str):
        return spec == "any" or hand == spec
    return hand in spec


def _check_identified_hands(cfg: dict, path: Path) -> None:
    spec = cfg["identified_with_hand"]
    if isinstance(spec, str):
        if not spec.strip():
            raise ValueError(f"{MARK} {path}: identified_with_hand must be a non-empty string or list of strings")
        multi = spec == "any"
    elif isinstance(spec, list) and spec and all(isinstance(h, str) and h.strip() for h in spec):
        multi = len(spec) > 1
    else:
        raise ValueError(f"{MARK} {path}: identified_with_hand must be a non-empty string or list of strings")
    if multi and cfg["distal_mass"]["mode"] != "as_built":
        raise ValueError(f"{MARK} {path}: multi-hand identified_with_hand requires distal_mass.mode='as_built'")


def load_config(path) -> dict:
    """The plant's config file, checked: every per-joint list has 7 values, every side its chain and gravity term."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{MARK} no plant config {path} (only arms with such a file have the identified plant)")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    needed = ("physics_dt", "identified_with_hand", "stiffness", "link_damping", "caps", "command_path", "gravity_term")
    needed += ("distal_mass", "sides")
    for key in needed:
        if key not in cfg:
            raise ValueError(f"{MARK} {path}: key {key!r} is missing")
    for side, s in cfg["sides"].items():
        for key in (*PER_JOINT, "joints"):
            if len(s[key]) != N_JOINTS:
                raise ValueError(f"{MARK} {path}: sides.{side}.{key} needs {N_JOINTS} values, has {len(s[key])}")
        if len(s["gravity_term"]) != 4 * N_JOINTS:
            raise ValueError(f"{MARK} {path}: sides.{side}.gravity_term needs {4 * N_JOINTS} values")
    for key in ("effort_nm", "velocity_rad_s"):
        if len(cfg["caps"][key]) != N_JOINTS:
            raise ValueError(f"{MARK} {path}: caps.{key} needs {N_JOINTS} values")
    if cfg["distal_mass"]["mode"] not in ("as_built", "robot"):
        raise ValueError(f"{MARK} {path}: distal_mass.mode is as_built | robot")
    _check_identified_hands(cfg, path)
    return cfg


class Ops(NamedTuple):
    """The array operations the command path needs from its caller's library."""

    zeros: Callable  # (num_envs) -> (num_envs, N_JOINTS) zeros
    copy: Callable  # (a) -> an independent copy
    sqrt: Callable
    abs: Callable
    clip: Callable  # (a, low, high), bounds a number or an array
    advance_ticks: Callable | None = None  # optional fused multi-tick stepper (returns (p, v) or None to fall back)


def numpy_ops() -> Ops:
    import numpy as np  # noqa: PLC0415 — the torch caller never needs it here

    return Ops(lambda n: np.zeros((n, N_JOINTS)), lambda a: a.copy(), np.sqrt, np.abs, np.clip)


class CommandPath:
    """Bridge hold, pure delay and reference generator for one arm; state per environment, clocks shared."""

    def __init__(self, num_envs: int, ops: Ops, physics_dt: float, delay_s: float, cfg: dict):
        self.ops = ops
        self.n_tick = max(1, int(round(physics_dt / TICK_S)))
        self.tick = physics_dt / self.n_tick
        self.dt = physics_dt
        self.delay = float(delay_s)
        self.hold_period = float(cfg["hold_period_s"])
        self.min_age = float(cfg["min_age_s"])
        self.arrival = float(cfg["arrival_time_s"])
        self.acc = float(cfg["acceleration_rad_s2"])
        self.command_period = cfg.get("command_period_s")
        self.p = ops.zeros(num_envs)
        self.v = ops.zeros(num_envs)
        self.target = ops.zeros(num_envs)
        self.t = 0.0
        self.t_active = -1.0e9
        self.next_hold = 0.0
        self.next_command = 0.0
        self.history: list[tuple] = []
        self.pending: list[tuple] = []
        self.started = False

    def reset(self, env_ids, q) -> None:
        """The reference of ``env_ids`` rests at ``q`` (rows of q match env_ids); commands on their way become q."""
        self.p[env_ids] = q
        self.v[env_ids] = 0.0
        self.target[env_ids] = q
        for _, val in self.history + self.pending:
            val[env_ids] = q
        self.started = True

    def _advance_range(self, seg_start: int, count: int) -> None:
        if count <= 0:
            return
        o = self.ops
        t_start = self.t + seg_start * self.tick
        if o.advance_ticks is not None:
            res = o.advance_ticks(
                self.p, self.v, self.target, t_start, self.t_active, count, self.tick, self.arrival, self.acc
            )
            if res is not None:
                self.p, self.v = res
                return
        for k in range(count):
            t = t_start + (k + 1) * self.tick
            left = max(self.arrival - (t - self.t_active), self.tick)
            d = self.target - self.p
            stop = o.sqrt(2.0 * self.acc * o.abs(d))
            want = o.clip(d / left, -stop, stop)
            self.v = self.v + o.clip(want - self.v, -self.acc * self.tick, self.acc * self.tick)
            self.p = self.p + self.v * self.tick

    def step(self, command):
        """Advance one physics step. ``command`` (N, 7) is the command present at its start; returns the reference
        and its rate at the END of the step (the law of a step uses the reference of the step's end)."""
        o = self.ops
        if self.command_period is None or self.t >= self.next_command - 1e-9 or not self.history:
            self.history.append((self.t, o.copy(command)))
            self.history = self.history[-16:]
            if self.command_period is not None:
                self.next_command += float(self.command_period)
        seg_start = 0
        for i in range(self.n_tick):
            t = self.t + (i + 1) * self.tick
            if t >= self.next_hold - 1e-9:
                old = [val for ta, val in self.history if ta <= self.next_hold - self.min_age + 1e-9]
                self.pending.append((self.next_hold + self.delay, o.copy(old[-1] if old else self.history[0][1])))
                self.next_hold += self.hold_period
            if self.pending and self.pending[0][0] <= t + 1e-9:
                self._advance_range(seg_start, i - seg_start)
                while self.pending and self.pending[0][0] <= t + 1e-9:
                    self.t_active, self.target = self.pending.pop(0)
                seg_start = i
        self._advance_range(seg_start, self.n_tick - seg_start)
        self.t += self.dt
        return self.p, self.v
