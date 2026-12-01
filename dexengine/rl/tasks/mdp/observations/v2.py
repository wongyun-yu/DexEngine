# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation V2 — coordinate-unified, de-duplicated, compressed obs (input redesign step 1).

Frames:
  - Proprio (q/dq) in the FLOATING-ROOT frame (robot base @ desk height, fixed Rz(±90)).
  - ALL object / reference-tracking / contact-geometry quantities in the VIRTUAL-WRIST frame.
  - ``gravity_dir`` expressed in the wrist frame restores absolute orientation cues.

Rotations:
  - 6D everywhere (first two rotation-matrix columns, Zhou et al. 2019).

Layout:
  - HandObservationV2  (96): proprio 30 + wrist tracking 21 + tip tracking 45.
  - ObjectStateV2      (87): obj kinematics 15 + ref tracking 18 + surface 35 + privileged 19.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ObservationTermCfg
from isaaclab.utils.math import (
    matrix_from_quat,
    quat_apply,
    quat_conjugate,
    quat_mul,
)

from dexengine.rl.tasks.mdp.observations.hand import HandObservation

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

# Reference trajectory rate (ref_dt = 0.02 s).
REF_FPS = 50.0


def rot6d_from_quat(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """6D rotation representation: first two COLUMNS of R (Zhou et al. 2019). (…,4)→(…,6)."""
    m = matrix_from_quat(quat_wxyz)  # (..., 3, 3)
    return torch.cat([m[..., :, 0], m[..., :, 1]], dim=-1)


def q_rot_vecs(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate a batch of K vectors per env by one quat per env: q (N,4), v (N,K,3) → (N,K,3)."""
    N, K = v.shape[0], v.shape[1]
    q_e = q.unsqueeze(1).expand(N, K, 4).contiguous().reshape(-1, 4)
    return quat_apply(q_e, v.contiguous().reshape(-1, 3)).reshape(N, K, 3)


@torch.jit.script
def _quat_mul_const(q: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Multiply batched wxyz quat ``q (N,4)`` by constant wxyz quat ``c (4,)`` in one fused TorchScript kernel."""
    w1, x1, y1, z1 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    w2, x2, y2, z2 = c[0], c[1], c[2], c[3]
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


@torch.jit.script
def _quat_const_mul(c: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Multiply constant wxyz quat ``c (4,)`` by batched wxyz quat ``q (N,4)`` in one fused TorchScript kernel."""
    w1, x1, y1, z1 = c[0], c[1], c[2], c[3]
    w2, x2, y2, z2 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def get_virtual_wrist_cached(
    env: ManagerBasedEnv,
    side: str,
    hand,
    palm_body_id: int,
    r_offset: torch.Tensor,
    t_offset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-step cached virtual-wrist state ``(pos_w, quat_w, lin_vel_w, ang_vel_w, quat_conj, rot_mat)``.

    Keyed on persistent ``body_link_pose_w`` / ``body_link_vel_w`` buffers (retaining strong references so CPython
    cannot recycle ids) and cleared in ``_reset_idx`` so post-reset obs never see stale pre-reset poses.
    """
    pose_buf = hand.data.body_link_pose_w
    vel_buf = hand.data.body_link_vel_w
    step = int(getattr(env, "common_step_counter", -1))
    key = (
        side,
        id(hand),
        int(palm_body_id),
        step,
        id(pose_buf),
        pose_buf._version,
        id(vel_buf),
        vel_buf._version,
        id(r_offset),
        r_offset._version,
        id(t_offset),
        t_offset._version,
    )
    cache = getattr(env, "_vw_pose_cache", None)
    if cache is None or cache[0] != step:
        cache = (step, {})
        env._vw_pose_cache = cache
    hit = cache[1].get(key)
    if hit is not None:
        return hit[0]

    link7_pose = pose_buf[:, palm_body_id, :]
    link7_vel = vel_buf[:, palm_body_id, :]
    link7_pos_w = link7_pose[:, :3]
    link7_quat_w = link7_pose[:, 3:7]
    link7_lin_vel = link7_vel[:, :3]
    link7_ang_vel = link7_vel[:, 3:6]
    vw_quat = _quat_mul_const(link7_quat_w, r_offset)
    link7_rot = matrix_from_quat(link7_quat_w)
    offset_w = torch.matmul(link7_rot, t_offset)
    vw_pos = link7_pos_w + offset_w
    vw_lin_vel = link7_lin_vel + torch.cross(link7_ang_vel, offset_w, dim=-1)
    vw_conj = quat_conjugate(vw_quat)
    vw_rot = matrix_from_quat(vw_quat)
    res = (vw_pos, vw_quat, vw_lin_vel, link7_ang_vel, vw_conj, vw_rot)
    cache[1][key] = (res, pose_buf, vel_buf, r_offset, t_offset)
    return res


class HandObservationV2(HandObservation):
    """(39+2F+9T)-dim per-hand proprio + reference tracking (frame-unified)."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        if not self._is_fullrobot:
            raise RuntimeError(
                "[HandObservationV2] full-robot mode required — the floating-hand path is "
                "legacy and not supported by obs V2."
            )
        if not self._has_body_orientations:
            raise RuntimeError(
                "[HandObservationV2] body_positions.npz has no orientations — regenerate "
                "the reference (wrist quats/ang-vels are required)."
            )
        _fk = getattr(env.trajectory_manager, "fk_finger_indices", None)
        self._tip_indices = list(_fk["tips_list"]) if _fk else [4, 6, 8, 10, 12]
        self._tip_indices_t = torch.tensor(self._tip_indices, device=env.device, dtype=torch.long)
        self._tip_body_ids = self._body_ids_tensor[self._tip_indices_t]
        self._grav_dir = torch.tensor([0.0, 0.0, -1.0], device=env.device)
        self._root_conj = quat_conjugate(self._floating_root_quat.unsqueeze(0))[0]
        self._root_rot = matrix_from_quat(self._floating_root_quat.unsqueeze(0))[0]
        self._floating_root_pos = env.scene.env_origins.clone()
        self._floating_root_pos[:, 2] += self._floating_root_z_offset
        _F = self._n_indep - 6
        _W = 18 + 2 * _F + 21 + 9 * len(self._tip_indices)
        print(
            f"[HandObservationV2:{self._hand_name}] {_W}-dim "
            f"(proprio {18 + 2 * _F} + wrist 21 + tips {len(self._tip_indices) * 9}); frames: proprio=root, "
            f"tracking=wrist; rot=6D"
        )

    def __call__(
        self,
        env: ManagerBasedEnv,
        hand_name: str = "right_hand",
        link7_to_wrist_offset: tuple[float, float, float] | None = None,
    ) -> torch.Tensor:
        asset = env.scene[self._hand_name]
        vw_pos, vw_quat, vw_lin_vel, vw_ang_vel, vw_conj, vw_rot = get_virtual_wrist_cached(
            env, self._side, asset, self._palm_body_id, self._link7_to_wrist_rot, self._link7_to_wrist_trans
        )
        return self._proprio_features(env, env.num_envs, asset, vw_ang_vel, vw_conj, vw_lin_vel, vw_pos, vw_quat, vw_rot)

    def _proprio_features(self, env, N, asset, vw_ang_vel, vw_conj, vw_lin_vel, vw_pos, vw_quat, vw_rot):
        """Proprio + wrist/tip tracking via batched matmul rotations (2 matmuls instead of 10 quat_apply calls)."""
        # Root-frame proprio: row-vector v @ R_root == R_root^T @ v == quat_apply(root_conj, v).
        root_vecs = torch.stack((vw_pos - self._floating_root_pos, vw_lin_vel, vw_ang_vel), dim=1)
        root_rot = torch.matmul(root_vecs, self._root_rot)
        q_wrist_pos, dq_wrist_lin, dq_wrist_ang = root_rot[:, 0], root_rot[:, 1], root_rot[:, 2]
        q_wrist_rot6d = rot6d_from_quat(_quat_const_mul(self._root_conj, vw_quat))
        q_fingers = asset.data.joint_pos[:, self._indep_joint_ids]
        dq_fingers = asset.data.joint_vel[:, self._indep_joint_ids]

        # Reference wrist & tip tracking
        ref_body = self._traj_mgr.get_reference_body_pos(env.episode_length_buf)
        origins = env.scene.env_origins
        cur_wrist_pos_l = vw_pos - origins
        ref_palm_pos = ref_body[f"{self._side}_body_pos"][:, 0, :]
        ref_palm_vel = ref_body[f"{self._side}_body_vel"][:, 0, :]
        ref_palm_quat = ref_body[f"{self._side}_body_quat"][:, 0, :]
        ref_palm_ang = ref_body[f"{self._side}_body_ang_vel"][:, 0, :]
        delta_wrist_rot6d = rot6d_from_quat(quat_mul(vw_conj, ref_palm_quat))

        tip_ids = self._tip_body_ids
        cur_tip_pos = asset.data.body_link_pos_w[:, tip_ids, :] - origins.unsqueeze(1)
        cur_tip_vel = asset.data.body_link_lin_vel_w[:, tip_ids, :]
        ref_tip_pos = ref_body[f"{self._side}_body_pos"][:, self._tip_indices_t, :]
        ref_tip_vel = ref_body[f"{self._side}_body_vel"][:, self._tip_indices_t, :]

        # Single batched rotation into virtual-wrist frame: V (N, 5+3T, 3) @ vw_rot (N, 3, 3)
        # Note: gravity_wf = R_vw^T @ [0, 0, -1] = -vw_rot[:, 2, :] (exact, zero multiply!).
        gravity_wf = -vw_rot[:, 2, :]
        wrist_stack = torch.stack(
            (
                ref_palm_pos - cur_wrist_pos_l,
                ref_palm_vel,
                ref_palm_vel - vw_lin_vel,
                ref_palm_ang,
                ref_palm_ang - vw_ang_vel,
            ),
            dim=1,
        )
        all_wf = torch.bmm(
            torch.cat((wrist_stack, ref_tip_pos - cur_tip_pos, ref_tip_vel, ref_tip_vel - cur_tip_vel), dim=1),
            vw_rot,
        )
        t_cnt = len(self._tip_indices)
        w_wf = all_wf[:, :5]
        tips_wf = all_wf[:, 5:].reshape(N, 3 * t_cnt * 3)

        return torch.cat(
            (
                q_wrist_pos,
                q_wrist_rot6d,
                q_fingers,
                dq_wrist_lin,
                dq_wrist_ang,
                dq_fingers,
                gravity_wf,
                w_wf[:, 0],
                delta_wrist_rot6d,
                w_wf[:, 1],
                w_wf[:, 2],
                w_wf[:, 3],
                w_wf[:, 4],
                tips_wf,
            ),
            dim=-1,
        )
