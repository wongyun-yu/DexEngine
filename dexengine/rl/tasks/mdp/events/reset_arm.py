"""Arm reset onto the reference: the IK cache pose at each env's start frame, parking and the left arm."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.managers import SceneEntityCfg

from dexengine.rl import lab_api as _lab
from dexengine.rl import lab_math as math_utils
from dexengine.rl.tasks import env_flags

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
from dexengine.rl.tasks.mdp.events.reset_cache import _envz_apply_root_z, _load_arm_ik_cache, reset_cache_all

#: Returned by a split-out step that did not return early (its caller then goes on).
_CONTINUE = object()


def reset_arm_to_trajectory(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008 — Isaac Lab term signature: the default names the scene entity
    arm_joint_names: list[str] | None = None,
    ee_body_name: str | None = None,
    ik_lambda_val: float = 0.005,
    left_arm_joint_expr: str | None = None,
) -> None:
    """Reset arm joints to place wrist at trajectory frame-0 pose.

    If pre-computed arm IK poses are available,
    directly teleports the arm joints to the converged positions. Otherwise falls
    back to a single DifferentialIK step from the current configuration.

    The pre-computed path is preferred because it provides ~100-step converged
    joint positions (sub-centimeter wrist error), while the single IK step
    fallback gives ~5cm initial error that needs PD convergence during stepping.

    This should be called AFTER reset_hands_to_trajectory (which sets fingers).

    Args:
        env: The environment.
        env_ids: Environments to reset.
        robot_cfg: Robot scene entity config.
        arm_joint_names: Arm joint name patterns. None = the active arm's right arm.
        ee_body_name: End-effector body name for IK. None = the active arm's right EE.
        ik_lambda_val: DLS regularization for IK (used only in fallback path).
        left_arm_joint_expr: LEFT arm joint regex. None = the active arm's. The
            cfg factories always pass all three from the arm spec (explicit
            dataflow); a None is resolved from the active selection, which dies
            when DEXENGINE_ARM is unset or unregistered — never a silent default.
    """
    if arm_joint_names is None or ee_body_name is None:
        # Missing values are filled from the **active arm**. The cfg factory always passes params, but a new wiring or
        # diagnostic call without them would silently drift onto another arm's joint names. The legacy arm fallback
        # (`or _ARM`) and that arm's default EE name are gone: without an active selection resolve_robot_selection
        # fails.
        from dexengine.robots.selection import resolve_robot_selection as _rrs

        _arm_now = _rrs()[0]
        if arm_joint_names is None:
            arm_joint_names = [_arm_now.joint_expr("right")]
        if ee_body_name is None:
            ee_body_name = _arm_now.ee_body_name("right")

    robot = env.scene[robot_cfg.name]

    return _pin_head_joints(env, env_ids, arm_joint_names, ee_body_name, ik_lambda_val, left_arm_joint_expr, robot)


def _add_joint_batch(batch: dict, asset, qpos: torch.Tensor, jids, *, write_state: bool = True) -> None:
    """Queue a joint-state and/or PD-target write for coalesced submission per articulation."""
    ids = jids.tolist() if isinstance(jids, torch.Tensor) else list(jids)
    entry = batch.get(id(asset))
    if entry is None:
        entry = [asset, [], [], [], []]
        batch[id(asset)] = entry
    if write_state:
        entry[1].append(qpos)
        entry[2].extend(ids)
    entry[3].append(qpos)
    entry[4].extend(ids)


def _flush_joint_batch(batch: dict, env_ids: torch.Tensor) -> None:
    """Submit 1 ``write_joint_state_to_sim`` and 1 ``set_joint_position_target`` per articulation."""
    for asset, st_qs, st_ids, tgt_qs, tgt_ids in batch.values():
        if st_qs:
            q_st = st_qs[0] if len(st_qs) == 1 else torch.cat(st_qs, dim=-1)
            asset.write_joint_state_to_sim(q_st, torch.zeros_like(q_st), joint_ids=st_ids, env_ids=env_ids)
        if tgt_qs:
            q_tgt = tgt_qs[0] if len(tgt_qs) == 1 else torch.cat(tgt_qs, dim=-1)
            asset.set_joint_position_target(q_tgt, joint_ids=tgt_ids, env_ids=env_ids)
    batch.clear()


def _pin_head_joints(env, env_ids, arm_joint_names, ee_body_name, ik_lambda_val, left_arm_joint_expr, robot):
    """Pin head joints, queue deferred finger resets, and dispatch left/right arm resets in coalesced writes."""
    batch: dict = {}
    pending = getattr(env, "_pending_hand_reset", None)
    if pending is not None:
        env._pending_hand_reset = None
        p_ids, rh_asset, rh_q, rh_jids, lh_asset, lh_q, lh_jids = pending
        if p_ids is env_ids:
            _add_joint_batch(batch, rh_asset, rh_q, rh_jids, write_state=True)
            _add_joint_batch(batch, lh_asset, lh_q, lh_jids, write_state=True)
        else:
            rh_asset.write_joint_state_to_sim(rh_q, torch.zeros_like(rh_q), rh_jids, p_ids)
            lh_asset.write_joint_state_to_sim(lh_q, torch.zeros_like(lh_q), lh_jids, p_ids)
            rh_asset.set_joint_position_target(rh_q, joint_ids=rh_jids, env_ids=p_ids)
            lh_asset.set_joint_position_target(lh_q, joint_ids=lh_jids, env_ids=p_ids)

    _head_ids = getattr(env, "_head_jids_t", None)
    if _head_ids is None:
        from dexengine.robots.selection import resolve_robot_selection as _rrs_head

        _arm_h = _rrs_head()[0]
        _names = list(getattr(_arm_h, "head_joint_names", ()) or ())
        _head_ids = robot.find_joints(_names)[0] if _names else []
        env._head_jids_t = _head_ids
        if _head_ids:
            _deg = [
                round(float(_lab.data(robot).default_joint_pos[0, j]) * 180.0 / 3.141592653589793, 1) for j in _head_ids
            ]
            print(f"[reset_arm_to_trajectory] head joints PD-pinned {_names} -> {_deg}deg", flush=True)
    if _head_ids:
        _hd = _lab.data(robot).default_joint_pos[env_ids][:, _head_ids]
        _add_joint_batch(batch, robot, _hd, _head_ids, write_state=False)

    traj_mgr = env.trajectory_manager
    from dexengine.rl.tasks.scene import split_artic as _split_artic

    _split_ev = _split_artic.enabled()
    left_robot = env.scene["left_hand"] if (_split_ev and "left_hand" in env.scene.keys()) else robot  # noqa: SIM118  — InteractiveScene has no __contains__
    if not hasattr(env, "_left_arm_jids_cache"):
        from dexengine.robots.selection import resolve_robot_selection as _rrs_l

        left_jids, _ = left_robot.find_joints(
            [left_arm_joint_expr if left_arm_joint_expr is not None else _rrs_l()[0].joint_expr("left")]
        )
        env._left_arm_jids_cache = left_jids
        env._arm_ik_joint_ids_left = left_jids
    left_jids = env._left_arm_jids_cache
    _bimanual = "left_hand_joint_pos" in env.action_manager._terms
    return _reset_arm_right_park_and_ik(
        env,
        env_ids,
        arm_joint_names,
        ee_body_name,
        ik_lambda_val,
        _bimanual,
        left_jids,
        left_robot,
        robot,
        traj_mgr,
        batch,
    )


def _reset_arm_right_park_and_ik(
    env, env_ids, arm_joint_names, ee_body_name, ik_lambda_val, _bimanual, left_jids, left_robot, robot, traj_mgr, batch
):
    """Right-park branch and the arm-IK cache / frame-0 IK reset (coalesced per-articulation writes)."""
    if left_jids and _bimanual:
        if not hasattr(env, "_arm_ik_cache_left"):
            env._arm_ik_cache_left = _load_arm_ik_cache(env, side="left")
            if env._arm_ik_cache_left is not None:
                env._left_arm_jids_t = torch.tensor(left_jids, device=env.device, dtype=torch.long)
        lc = getattr(env, "_arm_ik_cache_left", None)
        if lc is not None:
            clip_ids = traj_mgr.clip_ids[env_ids]
            cache_all_l, len_l = reset_cache_all(env, "left")
            if cache_all_l is not None:
                sf = traj_mgr.start_frames[env_ids].clamp(min=0)
                sf = torch.minimum(sf, len_l[clip_ids] - 1)
                left_jpos = cache_all_l[clip_ids, sf]  # (N,7) frame-indexed (RSI)
            else:
                left_jpos = lc[clip_ids]  # (N,7) frame-0
            _add_joint_batch(batch, left_robot, left_jpos, left_jids, write_state=True)
        else:
            left_defaults = _lab.data(left_robot).default_joint_pos[env_ids][:, left_jids]
            _add_joint_batch(batch, left_robot, left_defaults, left_jids, write_state=False)
            if not getattr(env, "_left_cache_warned", False):
                env._left_cache_warned = True
                print(
                    "[reset_arm_to_trajectory] WARNING: bimanual but NO left arm-IK cache "
                    "(arm_ik_poses_left/) — left arm pinned to default. Run "
                    "the arm IK stage (scripts/stage2_ground.sh) for the left side, all frames."
                )
    elif left_jids:
        left_defaults = _lab.data(left_robot).default_joint_pos[env_ids][:, left_jids]
        _add_joint_batch(batch, left_robot, left_defaults, left_jids, write_state=False)

    _ret = _park_right_arm(env, env_ids, arm_joint_names, robot, traj_mgr, batch)
    if _ret is not _CONTINUE:
        _flush_joint_batch(batch, env_ids)
        return _ret

    _flush_joint_batch(batch, env_ids)
    # --- Fallback: single IK step ---
    N = int(env_ids.numel())  # number of envs being reset (IK controller batch + jacobian select)
    _reset_arm_ik_from_wrist(env, env_ids, arm_joint_names, ee_body_name, ik_lambda_val, N, robot, traj_mgr)
    return None


def _park_right_arm(env, env_ids, arm_joint_names, robot, traj_mgr, batch):
    """LEFT-UNI right-park or right-arm IK-cache reset (queues into coalesced joint batch)."""
    if env_flags.get("DEXENGINE_RIGHT_PARK") == "1":
        if not hasattr(env, "_right_park_jids"):
            env._right_park_jids, _ = robot.find_joints(arm_joint_names)
            print(
                "[reset_arm_to_trajectory] RIGHT-PARK gate ACTIVE: right arm held at "
                "default pose (symmetric with the left arm's park; both hang straight down)"
            )
        rj = env._right_park_jids
        r_def = _lab.data(robot).default_joint_pos[env_ids][:, rj]
        _add_joint_batch(batch, robot, r_def, rj, write_state=True)
        _envz_apply_root_z(env, robot, traj_mgr, env_ids)
        return None

    if not hasattr(env, "_arm_ik_cache_right"):
        env._arm_ik_cache_right = _load_arm_ik_cache(env)
        if env._arm_ik_cache_right is not None:
            _ik_ids, _ = robot.find_joints(arm_joint_names)
            env._arm_ik_joint_ids_right = _ik_ids
            _act_side = "left" if any("left" in n for n in arm_joint_names) else "right"
            setattr(env, f"_arm_ik_joint_ids_{_act_side}", _ik_ids)

    _envz_apply_root_z(env, robot, traj_mgr, env_ids)

    if env._arm_ik_cache_right is not None:
        clip_ids = traj_mgr.clip_ids[env_ids]
        cache_all, len_r = reset_cache_all(env, "right")
        if cache_all is not None:
            sf = traj_mgr.start_frames[env_ids].clamp(min=0)
            sf = torch.minimum(sf, len_r[clip_ids] - 1)
            arm_jpos = cache_all[clip_ids, sf]  # (N, 7) frame-indexed
        else:
            arm_jpos = env._arm_ik_cache_right[clip_ids]  # (N, 7) frame-0
        _add_joint_batch(batch, robot, arm_jpos, env._arm_ik_joint_ids_right, write_state=True)
        return None
    return _CONTINUE


def _reset_arm_ik_from_wrist(env, env_ids, arm_joint_names, ee_body_name, ik_lambda_val, N, robot, traj_mgr):
    """Frame-0 wrist pose from the trajectory and the IK reset of the arm (statements unchanged)."""
    arm_joint_ids, ee_pos_b, ee_quat_b, ik_command, ik_controller, jacobian = _frame0_wrist_pose_world(
        env, env_ids, arm_joint_names, ee_body_name, ik_lambda_val, N, robot, traj_mgr
    )
    if jacobian.shape[0] > N:
        jacobian = jacobian[env_ids]

    # Current arm joint positions as starting point
    arm_joint_pos = _lab.data(robot).joint_pos[env_ids][:, arm_joint_ids].clone()

    # Single IK step: compute joint position delta toward target
    _lab.set_pose_command(ik_controller, ik_command, ee_pos_b, ee_quat_b)
    arm_joint_pos = ik_controller.compute(ee_pos_b, _lab.to_lab(ee_quat_b), jacobian, arm_joint_pos)

    # Teleport arm joints and set PD target
    robot.write_joint_state_to_sim(
        arm_joint_pos,
        torch.zeros_like(arm_joint_pos),
        joint_ids=arm_joint_ids,
        env_ids=env_ids,
    )
    robot.set_joint_position_target(
        arm_joint_pos,
        joint_ids=arm_joint_ids,
        env_ids=env_ids,
    )


def _frame0_wrist_pose_world(env, env_ids, arm_joint_names, ee_body_name, ik_lambda_val, N, robot, traj_mgr):
    """Get trajectory frame-0 wrist pose in world frame."""
    try:
        # get_wrist_pos/quat_w expects (num_envs,) shape, uses internal clip_ids.
        # We call with frame_ids=None (uses start_frames) then select env_ids.
        all_wrist_pos = traj_mgr.get_wrist_pos_w(None)  # (num_envs, 3)
        all_wrist_quat = traj_mgr.get_wrist_quat_w(None)  # (num_envs, 4)
        wrist_pos_w = all_wrist_pos[env_ids] + env.scene.env_origins[env_ids]
        wrist_quat_w = all_wrist_quat[env_ids]
    except RuntimeError as e:
        # wrist_poses_dir_right not configured AND arm_ik_poses unavailable.
        # Silently skipping here leaves the arm at its default rest pose, which is
        # far from the trajectory reference and causes immediate early termination
        # (fingers appear fixed at the rest-pose global coordinate while the
        # reference advances to the grasp position).  Raise loudly so the run owner
        # knows to set wrist_poses_dir_right in the training config.
        raise RuntimeError(
            "[reset_arm_to_trajectory] Cannot reset arm: no pre-computed arm IK poses "
            "found in arm_ik_poses_dir_right AND no wrist_poses_dir_right is configured as fallback. "
            "Set trajectory.wrist_poses_dir_right in the env config to enable the single-IK "
            "fallback, or regenerate the arm IK poses in preprocessing. "
            f"Original error: {e}"
        ) from e

    # Convert wrist target -> link7 target via the SIDE-AWARE mount, funneled through
    # mdp.wrist_kinematics. The old hardcoded Rz(+90) inverse was SIDE-BLIND: a
    # left-arm reset via this single-IK fallback would place link7 180deg wrong (same class
    # as the original left-wrist bug). Right is byte-identical. (Primary reset uses the
    # precomputed side-aware arm_ik_poses cache; this fallback only fires if it is absent.)
    from dexengine.rl.tasks.mdp.wrist_kinematics import mount_tensors, side_from_body_name, virtual_wrist_to_link7

    _, _r_inv, _t_off = mount_tensors(robot, side_from_body_name(ee_body_name), env.device)
    link7_pos_w, link7_quat_w = virtual_wrist_to_link7(wrist_pos_w, wrist_quat_w, _r_inv, _t_off)

    # Convert link7 world pose to robot root frame
    root_pos_w = _lab.data(robot).root_pos_w[env_ids]
    root_quat_w = _lab.data(robot).root_quat_w[env_ids]
    link7_pos_b, link7_quat_b = math_utils.subtract_frame_transforms(root_pos_w, root_quat_w, link7_pos_w, link7_quat_w)

    # Resolve arm joint IDs
    arm_joint_ids, _ = robot.find_joints(arm_joint_names)

    # Resolve EE body index
    ee_body_ids, _ = robot.find_bodies(ee_body_name)
    ee_body_idx = ee_body_ids[0]

    # Jacobian body index (fixed-base robots have one fewer row)
    if robot.is_fixed_base:
        jacobi_body_idx = ee_body_idx - 1
    else:
        jacobi_body_idx = ee_body_idx

    # Create IK controller for single-step solve
    ik_cfg = DifferentialIKControllerCfg(
        command_type="pose",
        use_relative_mode=False,
        ik_method="dls",
        ik_params={"lambda_val": ik_lambda_val},
    )
    ik_controller = DifferentialIKController(ik_cfg, num_envs=N, device=env.device)

    # IK target: link7 pose in robot root frame
    ik_command = torch.cat([link7_pos_b, link7_quat_b], dim=-1)  # (N, 7)

    # Current EE pose in root frame (from last sim step / default pose)
    ee_pos_w = _lab.data(robot).body_pos_w[env_ids, ee_body_idx]
    ee_quat_w = _lab.body_quat(robot, ee_body_idx, env_ids=env_ids, link=False)
    ee_pos_b, ee_quat_b = math_utils.subtract_frame_transforms(root_pos_w, root_quat_w, ee_pos_w, ee_quat_w)

    # Get Jacobian for arm joints only
    jacobian = _lab.view(robot).get_jacobians()[:, jacobi_body_idx, :, arm_joint_ids]
    return arm_joint_ids, ee_pos_b, ee_quat_b, ik_command, ik_controller, jacobian
