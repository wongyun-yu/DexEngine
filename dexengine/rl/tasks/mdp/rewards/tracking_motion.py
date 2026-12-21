"""Reference-tracking rewards on velocities, finger pose, power and action rate."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import RewardTermCfg

from dexengine.rl import lab_api as _lab

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
from dexengine.rl.tasks.mdp.naming import resolve_wrist_joints
from dexengine.rl.tasks.mdp.rewards.tracking_base import _PALM_IDX, _BimanualRewardBase


class RewardEefVel(_BimanualRewardBase):
    """Wrist linear velocity tracking: exp(-k * ||ref_vel - cur_vel||).

    Reference velocity comes from pre-computed MuJoCo FK body velocities
    (palm body, index 0).
    """

    def __call__(self, env: ManagerBasedEnv, k: float = 1.0, side: str = "both") -> torch.Tensor:
        ref_body = self._traj_mgr.get_reference_body_pos(env.episode_length_buf)

        def _side_vel(s: str) -> torch.Tensor:
            hand = env.scene[f"{s}_hand"]
            pid = self._rh_palm_body_id if s == "right" else self._lh_palm_body_id
            cur = _lab.data(hand).body_link_lin_vel_w[:, pid, :]
            return torch.exp(-k * torch.norm(ref_body[f"{s}_body_vel"][:, _PALM_IDX, :] - cur, dim=-1))

        if self._side == "right":
            return _side_vel("right")
        if self._side == "left":
            return _side_vel("left")
        return 0.5 * (_side_vel("right") + _side_vel("left"))


def _matched_columns(env, side: str, independent_ids: torch.Tensor) -> torch.Tensor:
    """Map articulation IDs in canonical order into the compact PhysX columns of get_reference_state.

    Resolve once at construction. The left placeholder can share the right permutation even with a
    different arm/head prefix length, so its reference columns are named on the source articulation.
    """
    tm = env.trajectory_manager
    source = "right" if side == "left" and tm._left_hand_ids is tm._right_hand_ids else side
    source_names = _lab.data(env.scene[f"{source}_hand"]).joint_names
    physical = getattr(tm, f"_{side}_hand_ids").tolist()
    if len(physical) != len(getattr(tm, f"_{side}_perm")) or any(i < 0 or i >= len(source_names) for i in physical):
        raise ValueError(f"Invalid {side} reference hand IDs: {physical}")
    column = {source_names[j]: i for i, j in enumerate(physical)}
    names = _lab.data(env.scene[f"{side}_hand"]).joint_names
    targets = [names[i] for i in independent_ids.tolist()]
    if source != side:
        targets = [name.replace("left_", "right_", 1) for name in targets]
    if len(column) != len(physical) or len(set(targets)) != len(targets) or not set(targets) <= column.keys():
        raise ValueError(f"Cannot match {side} independent joints {targets} to reference columns {list(column)}")
    return independent_ids.new_tensor([column[name] for name in targets])


class _JointTrackingBase(_BimanualRewardBase):
    """Keep legacy reward indexing unless the experiment explicitly opts into matching."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        order = cfg.params.get("joint_tracking_order", "legacy")
        if order not in ("legacy", "matched"):
            raise ValueError(f"Unknown joint_tracking_order={order!r}")
        if order == "legacy" or not getattr(self._traj_mgr, "_fingers_only", False):
            return  # floating hands already index both tensors with the same IDs
        if self._side != "left" and self._rh_indep_ids is not None:
            self._rh_traj_indep_ids = _matched_columns(env, "right", self._rh_indep_ids)
        if self._side != "right" and self._lh_indep_ids is not None:
            self._lh_traj_indep_ids = _matched_columns(env, "left", self._lh_indep_ids)


class RewardJointsVel(_JointTrackingBase):
    """Joint velocity tracking: exp(-k * mean(|ref_dq - cur_dq|)).

    Reference velocity is computed on-the-fly via finite difference:
    ``(qpos[t+1] - qpos[t]) * fps``.

    Full robots store compact reference columns and articulation-wide live velocities.
    Matched mode pairs those columns by physical joint name.
    """

    def __call__(
        self, env: ManagerBasedEnv, k: float = 1.0, side: str = "both", joint_tracking_order: str = "legacy"
    ) -> torch.Tensor:
        frame_ids = env.episode_length_buf
        ref_t = self._traj_mgr.get_reference_state(frame_ids)
        ref_t1 = self._traj_mgr.get_reference_state(frame_ids, frame_offset=1)

        def _side_jvel(s: str) -> torch.Tensor:
            hand = env.scene[f"{s}_hand"]
            traj_ids = self._rh_traj_indep_ids if s == "right" else self._lh_traj_indep_ids
            indep_ids = self._rh_indep_ids if s == "right" else self._lh_indep_ids
            key = f"{s}_hand_qpos"
            ref_dq = (ref_t1[key][:, traj_ids] - ref_t[key][:, traj_ids]) * self._fps
            cur_dq = _lab.data(hand).joint_vel[:, indep_ids]
            m = min(ref_dq.shape[-1], cur_dq.shape[-1])
            return torch.exp(-k * torch.abs(ref_dq[:, :m] - cur_dq[:, :m]).mean(dim=-1))

        if self._side == "right":
            return _side_jvel("right")
        if self._side == "left":
            return _side_jvel("left")
        return 0.5 * (_side_jvel("right") + _side_jvel("left"))


class RewardFingerPose(_JointTrackingBase):
    """Finger joint-angle tracking: exp(-k * mean(|q_ref - q_cur|)) over the independent
    finger joints, vs the retarget reference pose.

    The fingertip-POSITION terms leave a 1-2 DOF null space per finger on high-DoF hands
    (SharpA: 4-5 DOF/finger), which the policy fills with contorted/over-bent configurations
    that hit the tip position with the wrong pose. This term pins the finger pose to the
    faithful retarget. Matched mode uses the same physical columns as RewardJointsVel.
    """

    def __call__(
        self, env: ManagerBasedEnv, k: float = 4.0, side: str = "both", joint_tracking_order: str = "legacy"
    ) -> torch.Tensor:
        ref = self._traj_mgr.get_reference_state(env.episode_length_buf)

        def _pose(asset, indep_ids, traj_ids, ref_key):
            if indep_ids is None or len(indep_ids) == 0:
                return torch.ones(env.num_envs, device=env.device)  # no indep joints -> inert (1.0)
            ref_q = ref[ref_key][:, traj_ids]
            cur_q = _lab.data(asset).joint_pos[:, indep_ids]
            m = min(ref_q.shape[-1], cur_q.shape[-1])
            err = torch.abs(ref_q[:, :m] - cur_q[:, :m]).mean(dim=-1)
            return torch.exp(-k * err)

        if self._side == "right":
            return _pose(env.scene["right_hand"], self._rh_indep_ids, self._rh_traj_indep_ids, "right_hand_qpos")
        if self._side == "left":
            return _pose(env.scene["left_hand"], self._lh_indep_ids, self._lh_traj_indep_ids, "left_hand_qpos")
        return 0.5 * (
            _pose(env.scene["right_hand"], self._rh_indep_ids, self._rh_traj_indep_ids, "right_hand_qpos")
            + _pose(env.scene["left_hand"], self._lh_indep_ids, self._lh_traj_indep_ids, "left_hand_qpos")
        )


class RewardPower(_BimanualRewardBase):
    """Total power penalty: exp(-k * sum(|vel * torque|)).

    Penalizes excessive actuation effort across all joints.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedEnv):
        from dexengine.rl.tasks.mdp.actions import arm_plant as _AP

        if _AP.enabled() and float(getattr(cfg, "weight", 0.0)) != 0.0:
            raise ValueError(
                "[RewardPower] incompatible with DEXENGINE_ARM_PLANT=real_impedance: applied_torque reflects "
                "synthetic PD + explicit effort targets; strip power/power_left (--strip_power_reward 1)"
            )
        super().__init__(cfg, env)

    def __call__(self, env: ManagerBasedEnv, k: float = 10.0, side: str = "both") -> torch.Tensor:
        def _side_power(s: str) -> torch.Tensor:
            hand = env.scene[f"{s}_hand"]
            return torch.exp(
                -k * torch.sum(torch.abs(_lab.data(hand).joint_vel * _lab.data(hand).applied_torque), dim=-1)
            )

        if self._side == "right":
            return _side_power("right")
        if self._side == "left":
            return _side_power("left")
        return 0.5 * (_side_power("right") + _side_power("left"))


class RewardWristPower(_BimanualRewardBase):
    """Wrist power penalty: exp(-k * sum(|wrist_vel * wrist_torque|)).

    Only includes 6 wrist joints (pos_x/y/z + rot_x/y/z) per hand.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        rh = env.scene["right_hand"]
        lh = env.scene["left_hand"]
        self._rh_wrist_ids = self._find_joint_ids(rh, resolve_wrist_joints(rh, "right"))
        self._lh_wrist_ids = self._find_joint_ids(lh, resolve_wrist_joints(lh, "left"))

    def __call__(self, env: ManagerBasedEnv, k: float = 2.0, side: str = "both") -> torch.Tensor:
        N = env.num_envs

        def _side_wp(s: str, ids) -> torch.Tensor:
            if ids is None:
                return torch.ones(N, device=env.device)
            hand = env.scene[f"{s}_hand"]
            p = torch.sum(torch.abs(_lab.data(hand).joint_vel[:, ids] * _lab.data(hand).applied_torque[:, ids]), dim=-1)
            return torch.exp(-k * p)

        if self._side == "right":
            return _side_wp("right", self._rh_wrist_ids)
        if self._side == "left":
            return _side_wp("left", self._lh_wrist_ids)
        return 0.5 * (_side_wp("right", self._rh_wrist_ids) + _side_wp("left", self._lh_wrist_ids))


class RewardActionRate(_BimanualRewardBase):
    """Action rate penalty: exp(-k * ||action_t - action_{t-1}||).

    Penalizes the L1 norm of action changes between consecutive timesteps.
    This encourages smooth policy outputs without adding physical lag
    (unlike EMA filters or increased damping).

    Applies to all 12 action dims (6 wrist force/torque + 6 finger residuals).
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # Store previous actions per hand
        self._prev_rh_actions = None
        self._prev_lh_actions = None

    def __call__(self, env: ManagerBasedEnv, k: float = 1.0, side: str = "both") -> torch.Tensor:
        if self._side in ("right", "both"):
            rh_term = env.action_manager._terms["right_hand_joint_pos"]
            rh_actions = rh_term.raw_actions  # (N, 12)
            if self._prev_rh_actions is None:
                self._prev_rh_actions = rh_actions.clone()
            rh_delta = torch.sum(torch.abs(rh_actions - self._prev_rh_actions), dim=-1)
            self._prev_rh_actions.copy_(rh_actions)
            rh_reward = torch.exp(-k * rh_delta)

        if self._side in ("left", "both"):
            lh_term = env.action_manager._terms["left_hand_joint_pos"]
            lh_actions = lh_term.raw_actions  # (N, 12)
            if self._prev_lh_actions is None:
                self._prev_lh_actions = lh_actions.clone()
            lh_delta = torch.sum(torch.abs(lh_actions - self._prev_lh_actions), dim=-1)
            self._prev_lh_actions.copy_(lh_actions)
            lh_reward = torch.exp(-k * lh_delta)

        if self._side == "right":
            return rh_reward
        elif self._side == "left":
            return lh_reward
        else:
            return self._combine(rh_reward, lh_reward)
