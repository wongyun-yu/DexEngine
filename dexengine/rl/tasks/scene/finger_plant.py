"""Identified finger drive (switch ``finger_plant = identified``; launch default: rl.launch.sysid_default): the finger
joints get the damping, rotor
inertia and joint friction that were fitted to the real hand's recorded motion (docs/sysid.md), instead of the hand
file's rule values.

With the switch at its default (``nominal``) nothing here changes anything: ``identified`` returns the hand spec it
was given, and the finger actuator group is built from the hand file as before.

With the switch on, the hand spec the finger actuator group is built from (``scene/robot.py``) is replaced by a copy
with three fields from the plant's config file, ``configs/rl/finger_plant_<hand>.yaml``:

- ``finger_kd``        = ``kd_over_kp_s`` x the hand's ``finger_kp``, per joint (the stiffness itself stays the hand's);
- ``finger_armature``  = ``armature``;
- ``finger_friction``  = the Coulomb joint friction per joint (static = dynamic).

Both hands get the same values by joint: the config is keyed by RIGHT joint names, like the hand file's tables, and
the actuator group mirrors them. There is no added command delay and no code in the simulation loop: the plant is the
drive PhysX already runs.

What the values are tied to (the config file states each): the physics step, the hand's stiffness (only ratios to it
were identified, so the config records the stiffness it was fitted at and a different one is refused), and the
solver settings of ``make_combo_articulation_cfg``.

Values: one config file per hand. Nothing fitted lives in this module.
"""

from __future__ import annotations

import dataclasses
import math
import re
from pathlib import Path

import yaml

from dexengine.core.repo import CONFIGS_DIR
from dexengine.rl.tasks import env_flags
from dexengine.rl.tasks.mdp.actions import arm_command_path as ACP

MARK = "[FINGER_PLANT]"
SWITCH = "DEXENGINE_FINGER_PLANT"
NOMINAL, IDENTIFIED = "nominal", "identified"
_KP_REL_TOL = 1e-6


def mode() -> str:
    """The switch value; anything but the two known words fails."""
    m = (env_flags.get(SWITCH) or NOMINAL).strip().lower()
    if m not in (NOMINAL, IDENTIFIED):
        raise ValueError(f"{MARK} {SWITCH}={m!r}: {NOMINAL} | {IDENTIFIED}")
    return m


def enabled() -> bool:
    return mode() == IDENTIFIED


def config_path(hand: str, profile: str | None = None) -> Path:
    return ACP.plant_dir(profile, base_dir=CONFIGS_DIR) / f"finger_plant_{hand}.yaml"


def _number(v) -> bool:
    """A finite number that is not a YAML boolean (``true`` is an int in Python)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def load_config(path) -> dict:
    """The plant's config file, checked: a physics step, one damping ratio, one armature, and per joint the stiffness
    the values were fitted at and a friction, all positive (friction may be zero)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"{MARK} no plant config {path} (only hands with such a file have the identified finger drive)"
        )
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("physics_dt", "kd_over_kp_s", "armature", "joints"):
        if not isinstance(cfg, dict) or key not in cfg:
            raise ValueError(f"{MARK} {path}: key {key!r} is missing")
    for key in ("physics_dt", "kd_over_kp_s", "armature"):
        if not (_number(cfg[key]) and cfg[key] > 0):
            raise ValueError(f"{MARK} {path}: {key} must be a positive number, is {cfg[key]!r}")
    if not (isinstance(cfg["joints"], dict) and cfg["joints"]):
        raise ValueError(f"{MARK} {path}: joints must map each right finger joint name to its values")
    for name, j in cfg["joints"].items():
        if not (isinstance(j, dict) and set(j) == {"kp", "friction_nm"}):
            raise ValueError(f"{MARK} {path}: joints.{name} needs exactly kp and friction_nm")
        if not (_number(j["kp"]) and j["kp"] > 0):
            raise ValueError(f"{MARK} {path}: joints.{name}.kp must be positive, is {j['kp']!r}")
        if not (_number(j["friction_nm"]) and j["friction_nm"] >= 0):
            raise ValueError(f"{MARK} {path}: joints.{name}.friction_nm must not be negative, is {j['friction_nm']!r}")
    return cfg


def _value_for(table, joint: str, what: str) -> float:
    """The value of a hand-file table (a scalar, or a per-joint regex map) for one joint name."""
    if not isinstance(table, dict):
        return float(table)
    hits = [v for k, v in table.items() if re.fullmatch(k, joint)]
    if len(hits) != 1:
        raise ValueError(f"{MARK} {what}: {len(hits)} entries match joint {joint!r} (one is needed)")
    return float(hits[0])


def identified(hand, path=None):
    """The hand spec the finger actuator group is built from: ``hand`` itself with the nominal drive (the config is
    not read then), a copy with the identified damping, armature and joint friction otherwise. ``path``: the config
    file, by default the hand's."""
    if not enabled():
        return hand
    path = config_path(hand.name) if path is None else Path(path)
    cfg = load_config(path)
    joints = list(hand.finger_joint_names_right)
    if set(cfg["joints"]) != set(joints):
        odd = sorted(set(cfg["joints"]) ^ set(joints))
        raise ValueError(f"{MARK} {path}: joints differ from the hand's right finger joints: {odd}")
    ratio = float(cfg["kd_over_kp_s"])
    kd, friction = {}, {}
    for name in joints:
        kp = _value_for(hand.finger_kp, name, f"finger_kp of hand {hand.name!r}")
        fitted_at = float(cfg["joints"][name]["kp"])
        if abs(kp - fitted_at) > _KP_REL_TOL * max(abs(fitted_at), 1.0):
            raise ValueError(
                f"{MARK} {path}: joint {name} has stiffness {kp} in the hand file, but the plant's armature and "
                f"friction were fitted at {fitted_at}. Only ratios to the stiffness were identified, so the values "
                "do not carry over to another stiffness as they are"
            )
        kd[name] = ratio * kp
        friction[name] = float(cfg["joints"][name]["friction_nm"])
    armature = float(cfg["armature"])
    print(
        f"{MARK} hand={hand.name} identified finger drive: Kd = {ratio:g} s x Kp, armature {armature:g}, joint "
        f"friction {min(friction.values()):g}~{max(friction.values()):g} N·m on {len(joints)} joints per hand "
        f"({path.name})",
        flush=True,
    )
    return dataclasses.replace(hand, finger_kd=kd, finger_armature=armature, finger_friction=friction)


def check_physics_dt(physics_dt: float, hand) -> None:
    """With the identified drive on, the physics step must be the one the values were fitted at (the joint friction's
    effect depends on it). Nothing is read or checked with the nominal drive."""
    if not enabled():
        return
    fitted_at = float(load_config(config_path(hand.name))["physics_dt"])
    if abs(float(physics_dt) - fitted_at) > 1e-9:
        raise ValueError(
            f"{MARK} physics step {physics_dt} s, but the finger plant's values were identified at {fitted_at} s"
        )


def refuse_scalar_gains(finger_kp, finger_kd, ctx: str) -> None:
    """A scalar ``--finger_kp`` / ``--finger_kd`` replaces the whole table of the finger actuator group, the
    identified damping included, so the two cannot be combined. Nothing is checked with the nominal drive."""
    if finger_kp is None and finger_kd is None:
        return
    if enabled():
        raise ValueError(
            f"{MARK} [{ctx}] --finger_kp / --finger_kd cannot be combined with {SWITCH}={IDENTIFIED}: a scalar gain "
            "would replace the identified per-joint damping (and the stiffness its friction was fitted at)"
        )
