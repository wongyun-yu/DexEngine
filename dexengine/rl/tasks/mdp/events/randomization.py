"""Domain randomization events for object manipulation training.

Object gravity ramp: The object starts with disable_gravity=True and receives
a ramped external gravitational force (0 → mg). Scene gravity remains at 9.81
throughout, so the hand always experiences full gravity and the policy operates
in consistent conditions.

Friction decay: Object friction starts at 3x nominal and decays to 1x nominal.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from dexengine.core.physics import GRAVITY_MPS2
from dexengine.rl import lab_api as _lab
from dexengine.rl import lab_math as math_utils
from dexengine.rl.tasks.mdp import physx_props

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def gravity_progress(step: int, ramp_steps: int, start_fraction: float) -> float:
    """Gravity ramp progress at `step`: start_fraction → 1 over ramp_steps (the one formula `ramp_object_gravity` and
    the carried slots' hold (scene.extra_carry) read)."""
    raw_progress = min(step / max(ramp_steps, 1), 1.0)
    return start_fraction + (1.0 - start_fraction) * raw_progress


def ramp_object_gravity(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    # required; the effective value is resolved at runtime from --gravity_ramp_fraction in rl/train/runner.py
    # train_cfg_overrides (train) / pinned at eval. Every EventTerm caller passes it explicitly.
    ramp_steps: int,
    gravity_magnitude: float = GRAVITY_MPS2,
    object_name: str = "object_right",
    start_fraction: float = 0.0,
    disturb_force_n: float = 0.0,
    disturb_torque_nm: float = 0.0,
    disturb_prob: float = 0.35,
    disturb_hold_steps: int = 20,
    disturb_warmup_steps: int = 0,
) -> None:
    """Ramp object gravity from start_fraction to full via external force.

    The object has disable_gravity=True in its rigid body config, so PhysX
    scene gravity does not affect it. Instead, we apply an external downward
    force F = -m * g * progress to simulate gradually increasing gravity.

    IMPORTANT: this function MUST run every step — it cannot early-return after
    the ramp completes. The object's ``permanent_wrench_composer`` is cleared
    by ``RigidObject.reset()`` on every env reset (Isaac Lab zeros both the
    permanent and instantaneous wrench composers in asset.reset). If we skip
    the update after the ramp, the object becomes weightless the moment its
    episode resets and stays that way for the rest of training / eval.
    WHEN it runs is owned by ``mdp/gravity_wrench`` (event mode ``MODE``, applied by the
    env right before physics, after every pose write): an interval call at the end of the
    step left the first step after a gym ``env.reset()`` weightless and missed the pose
    writes (park / spawn hold) that happen between the end of a step and the next physics.

    The body-frame force is built HERE from the current orientation. Passing
    ``is_global=True`` instead lets the WrenchComposer rotate world->body with a link
    pose it caches at the first set after its last reset and keeps until the next one,
    so between resets the "gravity" turned with the object.

    Args:
        start_fraction: Initial gravity fraction (0.0 = weightless, 0.5 = half gravity).
            The ramp goes from start_fraction to 1.0 over ramp_steps.
            Default 0.0 for backward compatibility (hand-only task env).
            The arm-involved task env uses 0.5 for stable early contact.
    """
    progress = gravity_progress(env.common_step_counter, ramp_steps, start_fraction)

    obj = env.scene[object_name]
    num_envs = env.num_envs

    # The object's CURRENT mass, per object (the old shared `env._object_mass_total` gave the LEFT bowl the RIGHT
    # tool's mass). randomize_object_mass_at_reset rewrites it every episode (default_mass × scale, identity during
    # the frozen eval) through physx_props, which keeps this device mirror equal to PhysX — so the ramp's weight is
    # m·g of the body that is actually simulated, in training and in eval. (A mass read once at the first call
    # froze each env's first randomized sample: 0.77–1.43 g effective, also inside the frozen eval.)
    masses = physx_props.read_device(env, object_name, "mass", env.device)
    object_mass_total = masses.reshape(num_envs, -1).sum(dim=1)
    _logged = f"_object_mass_logged_{object_name}"
    if not getattr(env, _logged, False):
        setattr(env, _logged, True)
        # Task-5 runtime mass log: the ACTUAL physical mass per object once, so the loaded mass is always in the log.
        print(
            f"[object_mass] '{object_name}' total mass = "
            f"{float(object_mass_total.float().mean().item()):.5f} kg (runtime, per-object, current)"
        )

    # F = m * g * progress (downward = negative z), plus optional GPU disturbance wrench
    f_w = torch.zeros(num_envs, 3, device=env.device)
    f_w[:, 2] = -object_mass_total * gravity_magnitude * progress
    _write_gravity_and_disturbance(
        env,
        obj,
        object_name,
        f_w,
        disturb_force_n,
        disturb_torque_nm,
        disturb_prob,
        disturb_hold_steps,
        disturb_warmup_steps,
    )


def _write_gravity_and_disturbance(
    env, obj, object_name, f_w, force_n, torque_nm, prob, hold_steps, warmup_steps
) -> None:
    """Rotate world-frame gravity (+ optional disturbance) into body frame and write permanent wrench."""
    t_w = None
    if force_n > 0.0 or torque_nm > 0.0:
        from dexengine.rl.tasks.mdp.events import disturbance as _dist  # noqa: PLC0415

        f_w, t_w = _dist.apply_object_disturbance(
            env,
            object_name,
            f_w,
            force_n=force_n,
            torque_nm=torque_nm,
            prob=prob,
            hold_steps=hold_steps,
            warmup_steps=warmup_steps,
        )
    q_w = _lab.data(obj).root_link_quat_w
    forces = math_utils.quat_apply_inverse(q_w, f_w).unsqueeze(1)
    torques = math_utils.quat_apply_inverse(q_w, t_w).unsqueeze(1) if t_w is not None else torch.zeros_like(forces)
    obj.permanent_wrench_composer.set_forces_and_torques(forces=forces, torques=torques, body_ids=[0], is_global=False)


def randomize_object_friction(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    # required; the effective value is resolved at runtime from --gravity_ramp_fraction in rl/train/runner.py
    # train_cfg_overrides (train) / pinned at eval. Every EventTerm caller passes it explicitly.
    ramp_steps: int,
    nominal_friction: float = 2.0,
    initial_multiplier: float = 3.0,
    final_multiplier: float = 1.0,
    object_name: str = "object_right",
    ramp_stride: int = 16,
    start_step: int = 0,
    schedule: str = "linear",
) -> None:
    """Decay object friction from ``nominal * initial_multiplier`` to ``nominal * final_multiplier``.

    Note: unlike the gravity ramp, friction is a material property written to
    the physx view and PERSISTS across asset resets (Isaac Lab's
    RigidObject.reset clears external wrenches but does NOT touch material
    properties). So it is safe (though not harmful) to early-return after the
    ramp completes. We keep the optimization to avoid per-step material writes
    once the schedule is settled.
    """
    # Early return if ramp already completed for THIS object — material props persist across resets.
    done_map = getattr(env, "_friction_ramp_done", None)
    if isinstance(done_map, dict):
        if done_map.get(object_name, False):
            return
    elif done_map:
        return

    from dexengine.rl.tasks.mdp.events import friction_schedule as _fs  # noqa: PLC0415

    step = int(env.common_step_counter)
    end_step = int(start_step) + max(int(ramp_steps), 0)
    done = end_step <= int(start_step) or step >= end_step
    # Throttle CPU PhysX material writes during ramp (measured: -29% wall time on ramp iters); always write step 0
    # and the final step so nominal friction is exact.
    if ramp_stride > 1:
        last_map = getattr(env, "_friction_ramp_last_step", None)
        if not isinstance(last_map, dict):
            last_map = env._friction_ramp_last_step = {}
        if not done:
            last = last_map.get(object_name)
            if last is not None and 0 <= (step - last) < ramp_stride:
                return
            last_map[object_name] = step
        else:
            last_map.pop(object_name, None)
    start_f = float(nominal_friction) * float(initial_multiplier)
    end_f = float(nominal_friction) * float(final_multiplier)
    current_friction = _fs.interp_friction(start_f, end_f, step, int(start_step), end_step, schedule=schedule)

    obj = env.scene[object_name]
    num_envs = env.num_envs
    num_shapes = _lab.view(obj).max_shapes
    mat_props = torch.zeros(num_envs, num_shapes, 3, device="cpu")
    mat_props[:, :, 0] = current_friction  # static friction
    mat_props[:, :, 1] = current_friction  # dynamic friction
    mat_props[:, :, 2] = 0.0  # restitution
    physx_props.write(env, object_name, "material", mat_props, torch.arange(num_envs, device="cpu"))

    # Keep the **absolute value** the ramp last wrote: the only basis for the per-reset DR to multiply "this base value"
    # instead of "the current value".
    if not hasattr(env, "_friction_base"):
        env._friction_base = {}
    if not hasattr(env, "_friction_target"):
        env._friction_target = {}
    env._friction_base[object_name] = float(current_friction)
    env._friction_target[object_name] = float(end_f)

    if done:
        if not isinstance(getattr(env, "_friction_ramp_done", None), dict):
            env._friction_ramp_done = {}
        env._friction_ramp_done[object_name] = True


# ============================================================================
# Per-reset DR functions (Gate 0 cross-stage parity)
# Operate on a single
# "object" entity in the scene. Compatible with TACO env where the right-hand
# object is named "object".
# ============================================================================
def _dr_env_ids_cpu(env: ManagerBasedEnv, env_ids: torch.Tensor) -> torch.Tensor:
    """Cache env_ids.cpu() across the per-reset DR terms invoked with the same env_ids tensor."""
    if env_ids.device.type == "cpu":
        return env_ids
    key = (id(env_ids), env_ids._version)
    cached = getattr(env, "_dr_env_ids_cpu_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    out = env_ids.cpu()
    env._dr_env_ids_cpu_cache = (key, out, env_ids)
    return out


def _has_paired_restitution_term(env: ManagerBasedEnv, object_name: str) -> bool:
    """True when an active reset term runs randomize_object_restitution_at_reset on *object_name* after friction."""
    cache = getattr(env, "_dr_paired_restitution_cache", None)
    if cache is None:
        cache = env._dr_paired_restitution_cache = {}
    if object_name in cache:
        return cache[object_name]
    em = getattr(env, "event_manager", None)
    cfgs = getattr(em, "_mode_term_cfgs", {}).get("reset", ()) if em is not None else ()
    seen_fric = False
    paired = False
    for tcfg in cfgs:
        fn = getattr(tcfg, "func", None)
        fn = getattr(fn, "_fn", fn)  # unwrap profiler proxies if present
        obj = (getattr(tcfg, "params", None) or {}).get("object_name", "object_right")
        if obj != object_name:
            continue
        if fn is randomize_object_friction_at_reset:
            if getattr(tcfg, "min_step_count_between_reset", 0):
                break
            seen_fric = True
        elif seen_fric and fn is randomize_object_restitution_at_reset:
            if not getattr(tcfg, "min_step_count_between_reset", 0):
                paired = True
            break
    cache[object_name] = paired
    return paired


def randomize_object_mass_at_reset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    object_name: str = "object_right",
    mass_scale_range: tuple[float, float] = (0.7, 1.3),
) -> None:
    """Multiplicatively scale object mass at each episode reset (caches CPU defaults & inertia buffer)."""
    obj = env.scene[object_name]
    n_reset = len(env_ids)
    env_ids_cpu = _dr_env_ids_cpu(env, env_ids)

    lo, hi = mass_scale_range
    scales = torch.empty(n_reset, device="cpu").uniform_(lo, hi)

    masses = physx_props.read_buf(env, object_name, "mass")
    def_m_attr = f"_dr_default_mass_cpu_{object_name}"
    default_mass_cpu = getattr(env, def_m_attr, None)
    if default_mass_cpu is None:
        default_mass_cpu = _lab.data(obj).default_mass.cpu().reshape_as(masses)
        setattr(env, def_m_attr, default_mass_cpu)
    masses[env_ids_cpu] = default_mass_cpu[env_ids_cpu] * scales.unsqueeze(-1)
    physx_props.write(env, object_name, "mass", masses, env_ids_cpu, env_ids_dev=env_ids)

    in_buf_attr = f"_dr_inertias_buf_{object_name}"
    inertias = getattr(env, in_buf_attr, None)
    if inertias is None:
        inertias = _lab.view(obj).get_inertias().clone()
        setattr(env, in_buf_attr, inertias)
    def_i_attr = f"_dr_default_inertia_cpu_{object_name}"
    default_inertia_cpu = getattr(env, def_i_attr, None)
    if default_inertia_cpu is None:
        # Lab 3.1 keeps the body axis (N, 1, 9) even when the raw
        # PhysX view represents a rigid body as (N, 9).
        default_inertia_cpu = _lab.data(obj).default_inertia.cpu().reshape_as(inertias)
        setattr(env, def_i_attr, default_inertia_cpu)
    default_idx = default_inertia_cpu[env_ids_cpu]
    if default_idx.dim() == 2:
        inertias[env_ids_cpu] = default_idx * scales.unsqueeze(-1)
    else:
        inertias[env_ids_cpu] = default_idx * scales.view(n_reset, 1, 1)
    _lab.view(obj).set_inertias(inertias, env_ids_cpu)


def randomize_object_friction_at_reset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    object_name: str = "object_right",
    static_friction_scale_range: tuple[float, float] = (0.5, 1.5),
    dynamic_friction_scale_range: tuple[float, float] = (0.5, 1.5),
    band_mode: str = "scale",
) -> None:
    """Absolute-base friction DR at reset; coalesces material PhysX write with paired restitution DR when active."""
    from dexengine.rl.tasks.mdp.events import friction_schedule as _fs  # noqa: PLC0415

    n_reset = len(env_ids)
    env_ids_cpu = _dr_env_ids_cpu(env, env_ids)

    mat_props = physx_props.read_buf(env, object_name, "material")

    _default_f = float(getattr(env, "_default_object_friction", 2.0))
    _base = float(getattr(env, "_friction_base", {}).get(object_name, _default_f))
    _target = float(getattr(env, "_friction_target", {}).get(object_name, _default_f))
    _mode = "scale" if getattr(env, "_eval_freeze_active", False) else band_mode
    s_vals = _fs.sample_friction_values(
        n_reset, base=_base, target=_target, scale_range=static_friction_scale_range, band_mode=_mode
    )
    d_vals = _fs.sample_friction_values(
        n_reset, base=_base, target=_target, scale_range=dynamic_friction_scale_range, band_mode=_mode
    )

    _cur = mat_props[env_ids_cpu, :, 0]
    _live = _cur > 0
    _zero = torch.zeros_like(_cur)
    mat_props[env_ids_cpu, :, 0] = torch.where(_live, s_vals.unsqueeze(-1).expand_as(_cur), _zero)
    mat_props[env_ids_cpu, :, 1] = torch.where(_live, d_vals.unsqueeze(-1).expand_as(_cur), _zero)

    if _has_paired_restitution_term(env, object_name):
        pending = getattr(env, "_dr_pending_mat_write", None)
        if pending is None:
            pending = env._dr_pending_mat_write = {}
        pending[object_name] = (env_ids_cpu, env_ids, mat_props)
        return
    physx_props.write(env, object_name, "material", mat_props, env_ids_cpu, env_ids_dev=env_ids)


def randomize_object_restitution_at_reset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    object_name: str = "object_right",
    restitution_scale_range: tuple[float, float] = (0.5, 1.5),
) -> None:
    """Multiplicatively scale object restitution at reset (flushes coalesced friction+restitution material write)."""
    n_reset = len(env_ids)
    env_ids_cpu = _dr_env_ids_cpu(env, env_ids)

    pending = getattr(env, "_dr_pending_mat_write", None)
    stashed = pending.pop(object_name, None) if pending is not None else None
    if stashed is not None and stashed[0] is env_ids_cpu:
        mat_props = stashed[2]
    else:
        if stashed is not None:
            physx_props.write(env, object_name, "material", stashed[2], stashed[0], env_ids_dev=stashed[1])
        mat_props = physx_props.read_buf(env, object_name, "material")

    lo, hi = restitution_scale_range
    scales = torch.empty(n_reset, device="cpu").uniform_(lo, hi)

    mat_props[env_ids_cpu, :, 2] = mat_props[env_ids_cpu, :, 2] * scales.unsqueeze(-1)

    physx_props.write(env, object_name, "material", mat_props, env_ids_cpu, env_ids_dev=env_ids)


def randomize_object_com_at_reset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: object = None,
    offset_range_m: tuple[float, float] = (-0.02, 0.02),
    object_name: str = "object_right",
    com_offset_range_m: tuple[float, float] | None = None,
) -> None:
    """Apply a random per-axis COM offset at each episode reset (caches CPU COM buffer per object)."""
    if com_offset_range_m is not None:
        offset_range_m = com_offset_range_m

    obj = env.scene[object_name]
    n_reset = len(env_ids)
    env_ids_cpu = _dr_env_ids_cpu(env, env_ids)

    lo, hi = offset_range_m

    _buf_attr = f"_object_coms_buf_{object_name}"
    coms = getattr(env, _buf_attr, None)
    if coms is None:
        coms = _lab.view(obj).get_coms().clone()
        setattr(env, _buf_attr, coms)

    _com_attr = f"_object_default_coms_{object_name}"
    if not hasattr(env, _com_attr):
        setattr(env, _com_attr, coms.clone())
    _default_coms = getattr(env, _com_attr)

    rand_samples = torch.empty(n_reset, 3, device="cpu").uniform_(lo, hi)

    if coms.dim() == 2:
        coms[env_ids_cpu] = _default_coms[env_ids_cpu]
        coms[env_ids_cpu, :3] += rand_samples
    else:
        n_bodies = coms.shape[1]
        coms[env_ids_cpu] = _default_coms[env_ids_cpu]
        coms[env_ids_cpu, :, :3] += rand_samples.unsqueeze(1).expand(-1, n_bodies, -1)

    _lab.view(obj).set_coms(coms, env_ids_cpu)
