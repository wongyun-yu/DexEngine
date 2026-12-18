"""GPU-native sim-to-real domain randomization helpers (zero extra PhysX roundtrips).

Single owner of:
- Pre-physics object external disturbance forces & torques (piggybacked onto ``ramp_object_gravity``'s wrench write).
- Per-env GPU arm-plant torque gain & gravity-residual bias DR (works identically on Warp and Torch backends).
- Per-reset GPU finger PD stiffness & damping DR (strictly scoped to finger joints so arm plant stays zero-drive).
- Symmetric bimanual initial object XY/yaw spawn jitter (pure GPU tensor op, zero desk Z penetration).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from dexengine.rl import lab_api as _lab

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def apply_object_disturbance(
    env: ManagerBasedEnv,
    object_name: str,
    f_w: torch.Tensor,
    *,
    force_n: float = 0.0,
    torque_nm: float = 0.0,
    prob: float = 0.35,
    hold_steps: int = 20,
    warmup_steps: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add sporadic GPU-native disturbance wrenches to world-frame gravity force ``f_w``.

    Returns ``(f_w_total, torque_w)`` of shape ``(N, 3)``. No-op during eval freeze or warmup.
    """
    n = f_w.shape[0]
    dev = f_w.device
    if (
        (force_n <= 0.0 and torque_nm <= 0.0)
        or getattr(env, "_eval_freeze_active", False)
        or int(getattr(env, "common_step_counter", 0)) < int(warmup_steps)
    ):
        return f_w, torch.zeros_like(f_w)

    store = getattr(env, "_obj_disturb_state", None)
    if store is None:
        store = env._obj_disturb_state = {}
    st = store.get(object_name)
    if st is None or st["timer"].shape[0] != n:
        st = store[object_name] = {
            "timer": torch.zeros(n, dtype=torch.int32, device=dev),
            "force": torch.zeros(n, 3, dtype=f_w.dtype, device=dev),
            "torque": torch.zeros(n, 3, dtype=f_w.dtype, device=dev),
        }

    st["timer"] -= 1
    expired = st["timer"] <= 0
    if bool(expired.any()):
        idx = expired.nonzero(as_tuple=False).squeeze(-1)
        m = idx.numel()
        lo_h = max(1, int(hold_steps) // 2)
        hi_h = max(lo_h + 1, int(hold_steps) + 1)
        st["timer"][idx] = torch.randint(lo_h, hi_h, (m,), dtype=torch.int32, device=dev)
        active = (torch.rand(m, device=dev) < float(prob)).to(f_w.dtype).unsqueeze(-1)
        if force_n > 0.0:
            st["force"][idx] = torch.empty(m, 3, dtype=f_w.dtype, device=dev).uniform_(-force_n, force_n) * active
        else:
            st["force"][idx] = 0.0
        if torque_nm > 0.0:
            st["torque"][idx] = torch.empty(m, 3, dtype=f_w.dtype, device=dev).uniform_(-torque_nm, torque_nm) * active
        else:
            st["torque"][idx] = 0.0

    return f_w + st["force"], st["torque"]


def reset_arm_plant_dr(plant, env_ids, side: str) -> None:
    """Resample per-env GPU torque scale & bias buffers on ``plant`` for ``env_ids``."""
    scale = float(getattr(plant, "dr_scale", 0.0))
    bias = float(getattr(plant, "dr_bias_nm", 0.0))
    if scale <= 0.0 and bias <= 0.0:
        return
    if not hasattr(plant, "_dr_scale_buf"):
        plant._dr_scale_buf = {}
        plant._dr_bias_buf = {}
    if side not in plant._dr_scale_buf:
        n_j = plant.tau[side].shape[1]
        plant._dr_scale_buf[side] = torch.ones(plant.num_envs, n_j, dtype=torch.float32, device=plant.device)
        plant._dr_bias_buf[side] = torch.zeros(plant.num_envs, n_j, dtype=torch.float32, device=plant.device)
    if getattr(plant, "_dr_frozen", False):
        plant._dr_scale_buf[side][env_ids] = 1.0
        plant._dr_bias_buf[side][env_ids] = 0.0
        return
    sb, bb = plant._dr_scale_buf[side], plant._dr_bias_buf[side]
    if scale > 0.0:
        sb[env_ids] = torch.empty_like(sb[env_ids]).uniform_(max(0.1, 1.0 - scale), 1.0 + scale)
    else:
        sb[env_ids] = 1.0
    if bias > 0.0:
        bb[env_ids] = torch.empty_like(bb[env_ids]).uniform_(-bias, bias)
    else:
        bb[env_ids] = 0.0


def apply_arm_plant_dr(plant, side: str, tau: torch.Tensor, cap: torch.Tensor) -> torch.Tensor:
    """Apply GPU-native per-env torque gain & gravity-mismatch bias DR to arm plant torque."""
    if getattr(plant, "_dr_frozen", False):
        return tau
    sb = getattr(plant, "_dr_scale_buf", {}).get(side)
    bb = getattr(plant, "_dr_bias_buf", {}).get(side)
    if sb is None or bb is None:
        return tau
    out = tau * sb + bb
    return torch.maximum(torch.minimum(out, cap), -cap)


def randomize_finger_plant_at_reset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    *,
    stiffness_scale_range: tuple[float, float] = (1.0, 1.0),
    damping_scale_range: tuple[float, float] = (1.0, 1.0),
) -> None:
    """Per-reset GPU-native finger PD stiffness & damping DR (strictly finger joints; never touches arm joints)."""
    k_lo, k_hi = float(stiffness_scale_range[0]), float(stiffness_scale_range[1])
    d_lo, d_hi = float(damping_scale_range[0]), float(damping_scale_range[1])
    if k_lo == 1.0 and k_hi == 1.0 and d_lo == 1.0 and d_hi == 1.0 and not getattr(env, "_finger_dr_dirty", False):
        return
    if len(env_ids) == 0:
        return

    tm = getattr(env, "trajectory_manager", None)
    if tm is None or not getattr(tm, "_fingers_only", False):
        return
    pairs = []
    rh = env.scene["right_hand"]
    pairs.append(("right", rh, tm._right_hand_ids.tolist()))
    if "left_hand" in env.scene.keys():  # noqa: SIM118
        lh = env.scene["left_hand"]
        l_ids = tm._left_hand_ids.tolist()
        if l_ids and (lh is not rh or set(l_ids).isdisjoint(tm._right_hand_ids.tolist())):
            pairs.append(("left", lh, l_ids))

    cache = getattr(env, "_finger_dr_nominal", None)
    if cache is None:
        cache = env._finger_dr_nominal = {}

    n_reset = len(env_ids)
    identity = k_lo == 1.0 and k_hi == 1.0 and d_lo == 1.0 and d_hi == 1.0
    for tag, art, j_ids in pairs:
        if not j_ids:
            continue
        if tag not in cache:
            cache[tag] = (
                _lab.data(art).default_joint_stiffness[0, j_ids].clone(),
                _lab.data(art).default_joint_damping[0, j_ids].clone(),
            )
        nom_k, nom_d = cache[tag]
        if identity:
            k_val = nom_k.unsqueeze(0).expand(n_reset, -1)
            d_val = nom_d.unsqueeze(0).expand(n_reset, -1)
        else:
            ks = torch.empty(n_reset, 1, device=env.device).uniform_(k_lo, k_hi)
            ds = torch.empty(n_reset, 1, device=env.device).uniform_(d_lo, d_hi)
            k_val = nom_k.unsqueeze(0) * ks
            d_val = nom_d.unsqueeze(0) * ds
            env._finger_dr_dirty = True
        art.write_joint_stiffness_to_sim(k_val, joint_ids=j_ids, env_ids=env_ids)
        art.write_joint_damping_to_sim(d_val, joint_ids=j_ids, env_ids=env_ids)


def apply_object_spawn_jitter(
    env: ManagerBasedEnv,
    obj_pos: torch.Tensor,
    obj_quat: torch.Tensor,
    *,
    jitter_m: float = 0.0,
    jitter_deg: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply GPU-native XY position and yaw orientation jitter on object reset (zero Z penetration, eval-safe)."""
    if (jitter_m <= 0.0 and jitter_deg <= 0.0) or getattr(env, "_eval_freeze_active", False):
        return obj_pos, obj_quat
    n = obj_pos.shape[0]
    dev = obj_pos.device
    if jitter_m > 0.0:
        dxy = torch.empty(n, 2, device=dev, dtype=obj_pos.dtype).uniform_(-jitter_m, jitter_m)
        obj_pos = obj_pos.clone()
        obj_pos[:, :2] = obj_pos[:, :2] + dxy
    if jitter_deg > 0.0:
        rad = math.radians(float(jitter_deg))
        half_yaw = torch.empty(n, device=dev, dtype=obj_quat.dtype).uniform_(-rad, rad) * 0.5
        c = torch.cos(half_yaw)
        s = torch.sin(half_yaw)
        w, x, y, z = obj_quat.unbind(-1)
        obj_quat = torch.stack((c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w), dim=-1)
    return obj_pos, obj_quat
