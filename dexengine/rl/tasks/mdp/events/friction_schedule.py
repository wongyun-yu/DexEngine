"""Friction curriculum schedules, hand-friction ramping, and curriculum-band friction DR.

Single owner of:
- Friction interpolation curves (``linear``, ``cosine``, ``exp``) with optional delayed start step.
- Curriculum-band friction sampling (``scale`` vs ``upper_band`` where early resets span ``[target, base]`` and
  smoothly converge to ``target * [lo, hi]``).
- Runtime robot/hand collision friction ramping (``ramp_hand_friction``) and optional per-reset hand friction DR
  (``randomize_hand_friction_at_reset``), mirroring object ``friction_decay`` / ``physics_dr_friction`` via
  ``split_artic.robot_articulations``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from dexengine.rl import lab_api as _lab

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

SCHEDULES = ("linear", "cosine", "exp")
BAND_MODES = ("scale", "upper_band")


def interp_friction(
    start: float,
    end: float,
    step: int,
    start_step: int,
    end_step: int,
    schedule: str = "linear",
) -> float:
    """Interpolate a friction value from ``start`` to ``end`` over ``[start_step, end_step]``."""
    if schedule not in SCHEDULES:
        raise ValueError(f"unknown friction schedule {schedule!r} (expected one of {SCHEDULES})")
    if end_step <= start_step:
        return float(end)
    if step <= start_step:
        return float(start)
    if step >= end_step:
        return float(end)
    u = (step - start_step) / float(end_step - start_step)
    if schedule == "cosine":
        w = 0.5 * (1.0 - math.cos(math.pi * u))
        return float(start + (end - start) * w)
    if schedule == "exp" and start > 0.0 and end > 0.0:
        return float(start * ((end / start) ** u))
    return float(start + (end - start) * u)


def sample_friction_values(
    n_reset: int,
    *,
    base: float,
    target: float,
    scale_range: tuple[float, float],
    band_mode: str = "scale",
) -> torch.Tensor:
    """Sample ``(n_reset,)`` CPU friction values under ``scale`` or ``upper_band`` curriculum DR."""
    lo, hi = float(scale_range[0]), float(scale_range[1])
    if band_mode == "scale":
        return float(base) * torch.empty(n_reset, device="cpu").uniform_(lo, hi)
    if band_mode == "upper_band":
        tgt = max(float(target), 1e-4)
        hi_val = max(float(base), tgt * hi)
        # Anneal lower bound from `tgt` down to `tgt * lo` as `base` descends toward `tgt`, so early resets already
        # include `target` while high-friction samples bootstrap grasping, settling smoothly onto `[tgt*lo, tgt*hi]`.
        alpha = max(0.0, min(1.0, (float(base) - tgt) / tgt))
        lo_val = tgt * lo + (tgt - tgt * lo) * alpha
        lo_val = min(lo_val, hi_val)
        return torch.empty(n_reset, device="cpu").uniform_(lo_val, hi_val)
    raise ValueError(f"unknown friction band_mode {band_mode!r} (expected one of {BAND_MODES})")


def _robot_articulations(env: ManagerBasedEnv):
    from dexengine.rl.tasks.scene import split_artic  # noqa: PLC0415

    arts = split_artic.robot_articulations(env)
    if arts:
        return arts
    t = env.action_manager._terms.get("right_hand_joint_pos")
    asset = getattr(getattr(t, "_inner", None), "_asset", None)
    return [("right_hand_joint_pos asset", asset)] if asset is not None else []


def _cached_hand_materials(env: ManagerBasedEnv, name: str, art) -> torch.Tensor:
    cache = getattr(env, "_hand_fric_mat_cache", None)
    if cache is None:
        cache = env._hand_fric_mat_cache = {}
    mat = cache.get(name)
    if mat is None:
        mat = _lab.view(art).get_material_properties().clone()
        cache[name] = mat
    return mat


def ramp_hand_friction(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    *,
    start_friction: float,
    end_friction: float,
    ramp_steps: int,
    start_step: int = 0,
    schedule: str = "linear",
    ramp_stride: int = 16,
) -> None:
    """Decay robot/hand collision friction from ``start_friction`` to ``end_friction`` across robot articulations."""
    if getattr(env, "_hand_friction_ramp_done", False):
        return
    step = int(env.common_step_counter)
    end_step = int(start_step) + max(int(ramp_steps), 0)
    done = end_step <= int(start_step) or step >= end_step
    if ramp_stride > 1 and not done:
        last = getattr(env, "_hand_friction_ramp_last_step", None)
        if last is not None and 0 <= (step - last) < ramp_stride:
            return
        env._hand_friction_ramp_last_step = step
    else:
        env._hand_friction_ramp_last_step = None

    cur = interp_friction(start_friction, end_friction, step, int(start_step), end_step, schedule=schedule)
    env._hand_friction_base = float(cur)
    env._hand_friction_target = float(end_friction)

    all_ids = torch.arange(env.num_envs, device="cpu")
    for name, art in _robot_articulations(env):
        mat = _cached_hand_materials(env, name, art)
        mat[:, :, 0] = cur
        mat[:, :, 1] = cur
        _lab.view(art).set_material_properties(mat, all_ids)
    if done:
        env._hand_friction_ramp_done = True


def randomize_hand_friction_at_reset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    *,
    scale_range: tuple[float, float] = (1.0, 1.0),
    quantize: float = 0.05,
) -> None:
    """Per-reset robot/hand collision friction DR around current hand friction base (quantized to limit PhysX keys)."""
    lo, hi = float(scale_range[0]), float(scale_range[1])
    if lo == 1.0 and hi == 1.0 and not getattr(env, "_hand_fric_dr_dirty", False):
        return
    env_ids_cpu = env_ids if env_ids.device.type == "cpu" else env_ids.cpu()
    n_reset = len(env_ids_cpu)
    if n_reset == 0:
        return
    base = float(getattr(env, "_hand_friction_base", getattr(env, "_default_hand_friction", 2.0)))
    if lo == 1.0 and hi == 1.0:
        vals = torch.full((n_reset,), base, device="cpu")
    else:
        vals = base * torch.empty(n_reset, device="cpu").uniform_(lo, hi)
        if quantize > 0.0:
            vals = torch.round(vals / quantize) * quantize
        vals = vals.clamp(min=0.05)
        env._hand_fric_dr_dirty = True

    for name, art in _robot_articulations(env):
        mat = _cached_hand_materials(env, name, art)
        v = vals.unsqueeze(-1).expand(-1, mat.shape[1])
        mat[env_ids_cpu, :, 0] = v
        mat[env_ids_cpu, :, 1] = v
        _lab.view(art).set_material_properties(mat, env_ids_cpu)
