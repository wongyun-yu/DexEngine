"""Object keypoint tracking reward and its per-keypoint diagnostic."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import RewardTermCfg

from dexengine.core.desk import DESK_TOP_SURFACE_Z

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
from dexengine.rl.tasks.mdp.rewards.task_base import _TaskRewardBase


def _kp_missing_msg(missing: list[str], n_dirs: int) -> str:
    """Keypoints are a declared training asset (train_ready_util.OBJ_ASSETS): a requested keypoint
    reward whose asset is absent is an error, never a silent no-op. KEYPOINT=0 turns the reward off."""
    head = ", ".join(missing[:3]) + (" …" if len(missing) > 3 else "")
    return (
        f"[ObjKeypoint] keypoints_fps2.npy missing for {len(missing)}/{n_dirs} object mesh dirs ({head}) — "
        "the keypoint reward was requested (KEYPOINT=1). Restore the assets in this tree "
        "(check: python3 -m dexengine.placement.train_ready) or launch with KEYPOINT=0."
    )


def _load_kp_multi(mesh_dir: str, device):
    """--multi_object: comma-list mesh_dir (LOADER clip order) -> per-clip keypoint table.
    Returns None for a single dir (legacy path unchanged), else a dict:
      table (C, 2, 3) object-local keypoints (zeros where absent),
      valid (C,) bool — clip has keypoints_fps2.npy,
      far   (C,) long — per-clip farthest-from-surface-centroid keypoint index."""
    import os

    import numpy as np

    dirs = [d for d in str(mesh_dir).split(",") if d]
    if len(dirs) <= 1:
        return None
    C = len(dirs)
    missing = [d for d in dirs if not os.path.exists(os.path.join(d, "keypoints_fps2.npy"))]
    if missing:
        raise FileNotFoundError(_kp_missing_msg(missing, len(dirs)))
    table = torch.zeros(C, 2, 3, dtype=torch.float32, device=device)
    valid = torch.zeros(C, dtype=torch.bool, device=device)
    far = torch.zeros(C, dtype=torch.long, device=device)
    for i, d in enumerate(dirs):
        p = os.path.join(d, "keypoints_fps2.npy")
        arr = np.load(p).astype(np.float32)[:2]
        table[i, : arr.shape[0]] = torch.tensor(arr, device=device)
        valid[i] = True
        sp = np.load(os.path.join(d, "surface_points.npz"))["points"].astype(np.float64)
        far[i] = int(np.argmax(np.linalg.norm(arr.astype(np.float64) - sp.mean(0), axis=1)))
    return {"table": table, "valid": valid, "far": far}


def _kp_for_envs(multi, traj_mgr, kp_index: int, kp_farthest: int):
    """Per-env keypoint (N,3) + validity (N,) gathered from the per-clip table."""
    clip = traj_mgr.clip_ids
    idx = multi["far"][clip] if kp_farthest else torch.full_like(clip, int(kp_index))
    return multi["table"][clip, idx], multi["valid"][clip]


def _precomputed_p_ref(traj_mgr, side: str, kps_multi, kps: torch.Tensor | None):
    """Precompute ``(C, T, K, 3)`` reference world keypoints once when ``_ref_table`` exists and slowdown==1."""
    if getattr(traj_mgr, "_slowdown_factor", 1.0) != 1.0:
        return None
    tbl = getattr(traj_mgr, "_ref_table", None)
    if tbl is None:
        return None
    st = tbl.get("state")
    pos_key, quat_key = f"{side}_obj_pos", f"{side}_obj_quat"
    if not isinstance(st, dict) or pos_key not in st or quat_key not in st or "T" not in tbl:
        return None
    cache = tbl.setdefault("_kp_p_ref_cache", {})
    ckey = (side, id(kps_multi) if kps_multi is not None else id(kps))
    hit = cache.get(ckey)
    if hit is not None:
        return hit
    from isaaclab.utils.math import quat_apply  # noqa: PLC0415

    t_len = int(tbl["T"])
    rpos = st[pos_key].view(-1, t_len, 3)  # (C, T, 3)
    rquat = st[quat_key].view(-1, t_len, 4)  # (C, T, 4)
    c_cnt = rpos.shape[0]
    if kps_multi is not None:
        kp_loc = kps_multi["table"]  # (C, 2, 3)
        k_cnt = kp_loc.shape[1]
        kp_exp = kp_loc.unsqueeze(1).expand(c_cnt, t_len, k_cnt, 3)
    else:
        k_cnt = kps.shape[0]
        kp_exp = kps.view(1, 1, k_cnt, 3).expand(c_cnt, t_len, k_cnt, 3)
    rq_exp = rquat.unsqueeze(2).expand(c_cnt, t_len, k_cnt, 4)
    p_ref_tbl = rpos.unsqueeze(2) + quat_apply(
        rq_exp.contiguous().view(-1, 4), kp_exp.contiguous().view(-1, 3)
    ).view(c_cnt, t_len, k_cnt, 3)
    cache[ckey] = p_ref_tbl
    return p_ref_tbl


def _kp_world_poses(
    env: ManagerBasedEnv,
    object_key: str,
    side: str,
    traj_mgr,
    kp_index: int,
    kp_farthest: int,
    kps_multi,
    kps: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Per-step cached (p_sim, p_ref, kp_valid) world keypoint poses shared by RewardObjKeypoint and its diags."""
    from isaaclab.utils.math import quat_apply

    obj = env.scene[object_key]
    root_state = obj.data.root_state_w
    elen = env.episode_length_buf
    cids = traj_mgr.clip_ids
    step = int(getattr(env, "common_step_counter", 0))
    cache_key = (
        object_key,
        side,
        int(kp_index),
        int(kp_farthest),
        step,
        id(root_state),
        root_state._version,
        id(elen),
        elen._version,
        id(cids),
        cids._version,
    )
    cache = getattr(env, "_obj_kp_pose_cache", None)
    if cache is None or cache[0] != step:
        cache = (step, {})
        env._obj_kp_pose_cache = cache
    hit = cache[1].get(cache_key)
    if hit is not None:
        return hit[0]
    obj_pos = root_state[:, :3] - env.scene.env_origins
    obj_quat = root_state[:, 3:7]
    if kps_multi is not None:
        kp_exp, kp_valid = _kp_for_envs(kps_multi, traj_mgr, kp_index, kp_farthest)
    else:
        kp_valid = None
        kp_exp = kps[kp_index].unsqueeze(0).expand(obj_pos.shape[0], 3)
    p_sim = obj_pos + quat_apply(obj_quat, kp_exp)

    p_ref_tbl = _precomputed_p_ref(traj_mgr, side, kps_multi, kps)
    if p_ref_tbl is not None:
        af = (
            traj_mgr.side_abs_frames(side, elen, clamp=True)
            if getattr(traj_mgr, "per_side_clock", False) and hasattr(traj_mgr, "side_abs_frames")
            else traj_mgr._abs_frames(elen)
        )
        if kps_multi is not None and kp_farthest:
            k_sel = kps_multi["far"][cids]
            p_ref = p_ref_tbl[cids, af, k_sel]
        else:
            p_ref = p_ref_tbl[cids, af, int(kp_index)]
    else:
        ref_state = traj_mgr.get_reference_state(elen)
        ref_pos = ref_state[f"{side}_obj_pos"]
        ref_quat = ref_state[f"{side}_obj_quat"]
        p_ref = ref_pos + quat_apply(ref_quat, kp_exp)
    out = (p_sim, p_ref, kp_valid)
    cache[1][cache_key] = (out, root_state, elen, cids)
    return out


class RewardObjKeypoint(_TaskRewardBase):
    """Object keypoint position tracking: exp(-k * ||ref_kp_world - sim_kp_world||).

    For each FPS keypoint i stored in keypoints_fps2.npy (object-local coords, float32 (2,3)):
      p_sim_i = obj_pos + R(obj_quat) · kp_local_i
      p_ref_i = ref_obj_pos + R(ref_obj_quat) · kp_local_i
      reward_i = exp(-k * ||p_ref_i - p_sim_i||)

    Weight = W/2 of obj_pos weight for each term (ramped identically by ObjFollowSchedule).
    k=80 matches obj_pos. Centroid tracking remains in RewardObjPos — do not duplicate it here.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._kps: torch.Tensor | None = None  # lazily loaded (K, 3) float32
        self._kps_multi = None  # --multi_object per-clip table (dict)
        self._kps_loaded = False  # load once, on the first call

    def _load_kps(self, mesh_dir: str, device: torch.device) -> torch.Tensor:
        """Load object-local FPS keypoints (K, 3). A missing keypoints_fps2.npy is an error —
        see _kp_missing_msg (every training object must have them, train_ready_util.OBJ_ASSETS)."""
        import os

        import numpy as np

        if not mesh_dir:
            raise ValueError(
                f"[RewardObjKeypoint:{self._side}] mesh_dir param is required (there is no knife-120 fallback default)"
            )
        path = os.path.join(mesh_dir, "keypoints_fps2.npy")
        if not os.path.exists(path):
            raise FileNotFoundError(_kp_missing_msg([mesh_dir], 1))
        arr = np.load(path).astype(np.float32)  # (K, 3)
        return torch.tensor(arr, dtype=torch.float32, device=device)

    def __call__(
        self,
        env: ManagerBasedEnv,
        kp_index: int = 0,
        kp_farthest: int = 0,
        k: float = 80.0,
        side: str = "right",
        mesh_dir: str = "",
        # consumed via self._object_key (set in _TaskRewardBase); declared so IsaacLab param-validation passes
        object_key: str = "object_right",
    ) -> torch.Tensor:
        if not self._kps_loaded:
            self._kps_multi = _load_kp_multi(mesh_dir, env.device)
            if self._kps_multi is None:
                self._kps = self._load_kps(mesh_dir, env.device)
            self._kps_loaded = True

        if self._kps_multi is None and kp_index >= self._kps.shape[0]:
            raise IndexError(
                f"[RewardObjKeypoint:{self._side}] kp_index {kp_index} but {mesh_dir}/keypoints_fps2.npy "
                f"holds {self._kps.shape[0]} keypoints"
            )

        p_sim, p_ref, _kp_valid = _kp_world_poses(
            env, self._object_key, self._side, self._traj_mgr, kp_index, kp_farthest, self._kps_multi, self._kps
        )
        err = torch.norm(p_ref - p_sim, dim=-1)  # (N,)

        # Stash for diagnostics / W&B custom logging — keyed by (side, kp_index) so the LEFT
        # term does not clobber the RIGHT term's values (was keyed by kp_index only).
        if not hasattr(env, "_obj_kp_err"):
            env._obj_kp_err = {}
        env._obj_kp_err[(self._side, kp_index)] = err.detach()

        rew = torch.exp(-k * err)
        if not hasattr(env, "_obj_kp_reward"):
            env._obj_kp_reward = {}
        env._obj_kp_reward[(self._side, kp_index)] = rew.detach()

        if _kp_valid is not None:  # multi-object: zero envs whose clip has no keypoints
            rew = rew * _kp_valid.float()
        return rew


class RewardObjKeypointDiag(_TaskRewardBase):
    """Zero-weight diagnostic: object keypoint tracking error (cm) for W&B logging.

    Mirrors the ObjectTrackingSplitDiag pattern: registered at weight 1e-9, rescaled
    by 1e9 in the W&B logger so the dashboard shows true-scale values.

    component="err_cm"  -> per-keypoint error in cm (kp_index selects which one)
    component="mean"    -> mean of kp0 and kp1 errors in cm (kp_index ignored)
    component="tip_z_cm" -> SIM keypoint z above the desk surface (cm). Knife-specific tip-height
                            metric (use kp_index = FARTHEST keypoint = the tip): center-based
                            completion/lift are blind to tip drag because the reference lifts the
                            tip by ROTATING the knife.
    component="tip_drag" -> 1.0 while the REF tip is airborne (> desk_z + ref_airborne_m) but the
                            SIM tip is still at desk level (< desk_z + drag_below_m), else 0.
                            Episode mean == fraction of ref-airborne time spent dragging (per env).
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._kps: torch.Tensor | None = None  # lazily loaded (2, 3) float32
        self._kps_multi = None  # --multi_object per-clip table (dict)
        self._kps_loaded = False
        self._kp_farthest = 0  # stashed from __call__ (params)

    def _load_kps(self, mesh_dir: str, device: torch.device) -> torch.Tensor:
        import os

        import numpy as np

        if not mesh_dir:
            raise ValueError(
                "[RewardObjKeypointDiag] mesh_dir param is required (there is no knife-120 fallback default)"
            )
        path = os.path.join(mesh_dir, "keypoints_fps2.npy")
        arr = np.load(path).astype(np.float32)  # (2, 3)
        return torch.tensor(arr, dtype=torch.float32, device=device)

    def _kp_exp(self, env, kp_index: int, mesh_dir: str, N: int) -> torch.Tensor:
        """(N,3) keypoint: shared (single mesh) or per-clip gather (--multi_object)."""
        if not self._kps_loaded:
            self._kps_multi = _load_kp_multi(mesh_dir, env.device)
            if self._kps_multi is None:
                self._kps = self._load_kps(mesh_dir, env.device)
            self._kps_loaded = True
        if self._kps_multi is not None:
            kp_exp, _ = _kp_for_envs(self._kps_multi, self._traj_mgr, kp_index, self._kp_farthest)
            return kp_exp
        return self._kps[kp_index].unsqueeze(0).expand(N, 3)

    def _ensure_kps(self, env: ManagerBasedEnv, mesh_dir: str) -> None:
        if not self._kps_loaded:
            self._kps_multi = _load_kp_multi(mesh_dir, env.device)
            if self._kps_multi is None:
                self._kps = self._load_kps(mesh_dir, env.device)
            self._kps_loaded = True

    def _compute_err(self, env: ManagerBasedEnv, kp_index: int, mesh_dir: str) -> torch.Tensor:
        self._ensure_kps(env, mesh_dir)
        p_sim, p_ref, _ = _kp_world_poses(
            env, self._object_key, self._side, self._traj_mgr, kp_index, self._kp_farthest, self._kps_multi, self._kps
        )
        return torch.norm(p_ref - p_sim, dim=-1)  # (N,) in metres

    def _tip_z(self, env: ManagerBasedEnv, kp_index: int, mesh_dir: str) -> tuple[torch.Tensor, torch.Tensor]:
        """(z_sim, z_ref) of keypoint *kp_index* in world z (== env-local z; env origins have z=0)."""
        self._ensure_kps(env, mesh_dir)
        p_sim, p_ref, _ = _kp_world_poses(
            env, self._object_key, self._side, self._traj_mgr, kp_index, self._kp_farthest, self._kps_multi, self._kps
        )
        return p_sim[:, 2], p_ref[:, 2]

    def __call__(
        self,
        env: ManagerBasedEnv,
        component: str = "err_cm",
        kp_index: int = 0,
        kp_farthest: int = 0,
        side: str = "right",
        mesh_dir: str = "",
        desk_z: float = DESK_TOP_SURFACE_Z,  # tabletop top surface z (DESK_HEIGHT, cfg.constants)
        ref_airborne_m: float = 0.05,  # ref tip counts as airborne above desk_z + this
        drag_below_m: float = 0.02,  # sim tip counts as dragging below desk_z + this
        object_key: str = "object_right",  # consumed via self._object_key; declared for IsaacLab param-validation
    ) -> torch.Tensor:
        self._kp_farthest = int(kp_farthest)
        if component == "mean":
            err0 = self._compute_err(env, 0, mesh_dir)
            err1 = self._compute_err(env, 1, mesh_dir)
            return ((err0 + err1) * 0.5) * 100.0  # cm
        elif component == "tip_z_cm":
            z_sim, _ = self._tip_z(env, kp_index, mesh_dir)
            return (z_sim - desk_z) * 100.0  # cm above desk
        elif component == "tip_drag":
            z_sim, z_ref = self._tip_z(env, kp_index, mesh_dir)
            return ((z_ref > desk_z + ref_airborne_m) & (z_sim < desk_z + drag_below_m)).float()
        else:  # "err_cm"
            return self._compute_err(env, kp_index, mesh_dir) * 100.0  # cm
