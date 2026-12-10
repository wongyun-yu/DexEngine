"""Launch default of the identified plants: a robot that has them trains with them.

The switch fields keep their defaults (``arm_plant = ideal``, ``finger_plant = nominal``): records written before the
plants existed read those. The default of a *launch* is resolved here, from the plant config files alone:

  arm_plant     = real_impedance  when ``configs/rl/arm_plant_<arm>.yaml`` exists and its ``identified_with_hand`` is
                                  the launch's hand (the same statement the plant and the arm-path retiming check);
  arm_plant_obs = 1               on train/smoke launches whenever ``arm_plant`` resolves to ``real_impedance`` (v0.4),
                                  unless stated by the launch (``--set arm_plant_obs=0``);
  finger_plant  = identified      when ``configs/rl/finger_plant_<hand>.yaml`` exists.

A value the caller gives (``--set arm_plant=ideal``, a recorded launch environment) always wins. A training or smoke
launch that gives none gets the identified value, written to its switches record as a given value. A judge, render or
replay launch takes the training run's record (``--switches-from``); without a record it must state the two switches
itself and dies otherwise — a checkpoint trained before this default would silently be judged on another plant.
The applied values are printed with ``[SYSID_DEFAULT]``.
"""

from __future__ import annotations

from dexengine.rl.launch.recipe import RecipeError
from dexengine.rl.launch.request import RECORD_MODES, Request
from dexengine.rl.tasks import switches
from dexengine.rl.tasks.mdp.actions import arm_command_path as ACP  # yaml only
from dexengine.rl.tasks.scene import finger_plant as FP  # yaml only

MARK = "[SYSID_DEFAULT]"
ARM_ENV = switches.ENV_NAME["arm_plant"]
ARM_OBS_ENV = switches.ENV_NAME["arm_plant_obs"]
FINGER_ENV = switches.ENV_NAME["finger_plant"]
PROFILE_ENV = switches.ENV_NAME["plant_profile"]


def identified(arm: str, hand: str, profile: str | None = None) -> dict:
    """{switch environment name: identified value} of the plants identified for this arm and hand."""
    out = {}
    path = ACP.config_path(arm, profile=profile)
    if path.is_file() and ACP.hand_matches(ACP.load_config(path), hand):
        out[ARM_ENV] = ACP.REAL_IMPEDANCE
    if FP.config_path(hand, profile=profile).is_file():
        out[FINGER_ENV] = FP.IDENTIFIED
    return out


def apply(req: Request, env: dict) -> str:
    """Put the identified values a training launch did not state into ``env``; return the marker line."""
    profile = env.get(PROFILE_ENV, "")
    want = identified(req.arm, req.hand, profile=profile) if profile else identified(req.arm, req.hand)
    if not want and not profile:
        pub_want = identified(req.arm, req.hand, profile="public")
        if pub_want:
            off = {ARM_ENV: ACP.IDEAL, FINGER_ENV: FP.NOMINAL}
            all_off = all(env.get(k) == off[k] for k in pub_want)
            want = pub_want if all_off else {PROFILE_ENV: "public", **pub_want}
    robot = f"{req.arm}/{req.hand}"
    if not want:
        return f"{MARK} {robot}: no identified plant (no config for this arm and hand)"
    stated = {k: env[k] for k in want if k in env}
    missing = {k: v for k, v in want.items() if k not in env}
    said = ", ".join(f"{switches.FIELD_OF[k]}={v} (stated by the launch)" for k, v in stated.items())
    if req.mode in RECORD_MODES:
        if req.switches_from:
            return f"{MARK} {robot} {req.mode}: the training record decides ({req.switches_from})"
        if missing:
            names = ", ".join(switches.FIELD_OF[k] for k in missing)
            raise RecipeError(
                f"{MARK} {robot} {req.mode} without --switches-from: state {names} (this robot has identified "
                "plants, and training launches use them by default; a checkpoint is judged under the switches it "
                "was trained with)"
            )
        return f"{MARK} {robot} {req.mode}: {said}"
    env.update(missing)
    parts = [f"{switches.FIELD_OF[k]}={v} (default of this robot)" for k, v in missing.items()]
    if said:
        parts.append(said)
    # v0.4 default: enable arm_plant_obs whenever training runs with arm_plant=real_impedance, unless stated.
    if env.get(ARM_ENV) == ACP.REAL_IMPEDANCE:
        if ARM_OBS_ENV not in env:
            env[ARM_OBS_ENV] = "1"
            parts.append("arm_plant_obs=1 (default with real_impedance)")
        else:
            parts.append(f"arm_plant_obs={env[ARM_OBS_ENV]} (stated by the launch)")
    return f"{MARK} {robot} {req.mode}: " + ", ".join(parts)
