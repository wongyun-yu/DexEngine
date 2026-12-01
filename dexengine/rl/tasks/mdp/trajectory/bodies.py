"""Reference body and fingertip positions from the precomputed forward kinematics: the per-step lookup (the loading
side is BodyLoadMixin in bodies_load.py)."""

from __future__ import annotations

import torch


class BodyPositionMixin:
    """Methods of :class:`TrajectoryManager` (reference body and fingertip positions from the precomputed forward
    kinematics)."""

    def get_reference_body_pos(self, frame_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Get reference body positions/velocities/orientations for all envs.

        Results are cached per step — multiple calls with the same frame_ids
        return the cached result without recomputing.

        Positions are pre-rotated to match the PhysX body_link_pos_w frame
        (rotation baked into joint axes by MJCF→USD converter).

        Args:
            frame_ids: Frame indices of shape (num_envs,). Typically env.episode_length_buf.
                RSI start_frames offset is added internally.

        Returns:
            Dictionary with keys:
            - right_body_pos: (num_envs, n_bodies, 3) in PhysX env-local frame
            - left_body_pos: (num_envs, n_bodies, 3)
            - right_body_vel: (num_envs, n_bodies, 3) rotated to PhysX frame
            - left_body_vel: (num_envs, n_bodies, 3)
            - right_tip_pos: (num_envs, n_tips, 3) in PhysX env-local frame
            - left_tip_pos: (num_envs, n_tips, 3)
            - right_body_quat: (num_envs, n_bodies, 4) wxyz (if available)
            - left_body_quat: (num_envs, n_bodies, 4) wxyz (if available)
            - right_body_ang_vel: (num_envs, n_bodies, 3) (if available)
            - left_body_ang_vel: (num_envs, n_bodies, 3) (if available)
        """
        return self._cached_body_pos(frame_ids)

    def _rotated_body_tables(self) -> dict[str, torch.Tensor]:
        """Static (C, T, B, 3/4) body tables, pre-rotated once on GPU when `_rotate` is enabled."""
        cached = getattr(self, "_body_tables_cache", None)
        if cached is not None:
            return cached
        pos_keys = (
            ("right_body_pos", self._right_body_pos),
            ("left_body_pos", self._left_body_pos),
            ("right_tip_pos", self._right_tip_pos),
            ("left_tip_pos", self._left_tip_pos),
        )
        vel_keys = (("right_body_vel", self._right_body_vel), ("left_body_vel", self._left_body_vel))
        tbl: dict[str, torch.Tensor] = {}
        if self._rotate:
            rz_t = self._rz_mat.T
            for k, t in pos_keys:
                tbl[k] = (t.reshape(-1, 3) @ rz_t + self._z_offset).reshape(t.shape)
            for k, t in vel_keys:
                tbl[k] = (t.reshape(-1, 3) @ rz_t).reshape(t.shape)
            if self._has_body_orientations:
                for k, t in (("right_body_quat", self._right_body_quat), ("left_body_quat", self._left_body_quat)):
                    tbl[k] = self._rotate_quat_batch(t.reshape(-1, 4)).reshape(t.shape)
                for k, t in (
                    ("right_body_ang_vel", self._right_body_ang_vel),
                    ("left_body_ang_vel", self._left_body_ang_vel),
                ):
                    tbl[k] = (t.reshape(-1, 3) @ rz_t).reshape(t.shape)
        else:
            tbl = dict((*pos_keys, *vel_keys))
            if self._has_body_orientations:
                tbl["right_body_quat"] = self._right_body_quat
                tbl["left_body_quat"] = self._left_body_quat
                tbl["right_body_ang_vel"] = self._right_body_ang_vel
                tbl["left_body_ang_vel"] = self._left_body_ang_vel
        self._body_tables_cache = tbl
        return tbl

    def _cached_body_pos(self, frame_ids):
        """Zero-sync per-step cache keyed by PyTorch tensor version counters; gathers from pre-rotated tables."""
        vkey, refs = self._ref_version_key(frame_ids)
        if self._cache_body_pos is not None and getattr(self, "_cache_body_vkey", None) == vkey:
            return self._cache_body_pos

        if self.per_side_clock:
            clamped_r = self.side_abs_frames("right", frame_ids, clamp=True)
            clamped_l = self.side_abs_frames("left", frame_ids, clamp=True)
        else:
            clamped_r = self._abs_frames(frame_ids)
            clamped_l = clamped_r
        clip_ids = self.clip_ids
        tbl = self._rotated_body_tables()
        result = {
            "right_body_pos": tbl["right_body_pos"][clip_ids, clamped_r],
            "left_body_pos": tbl["left_body_pos"][clip_ids, clamped_l],
            "right_body_vel": tbl["right_body_vel"][clip_ids, clamped_r],
            "left_body_vel": tbl["left_body_vel"][clip_ids, clamped_l],
            "right_tip_pos": tbl["right_tip_pos"][clip_ids, clamped_r],
            "left_tip_pos": tbl["left_tip_pos"][clip_ids, clamped_l],
        }
        if self._has_body_orientations:
            result["right_body_quat"] = tbl["right_body_quat"][clip_ids, clamped_r]
            result["left_body_quat"] = tbl["left_body_quat"][clip_ids, clamped_l]
            result["right_body_ang_vel"] = tbl["right_body_ang_vel"][clip_ids, clamped_r]
            result["left_body_ang_vel"] = tbl["left_body_ang_vel"][clip_ids, clamped_l]

        self._cache_body_pos = result
        self._cache_body_vkey = vkey
        self._cache_body_refs = refs
        return result

    @property
    def n_body_positions(self) -> int:
        """Number of matched body positions per hand."""
        return self._n_matched_bodies

    @property
    def has_body_orientations(self) -> bool:
        """Whether body quaternions and angular velocities are available."""
        return self._has_body_orientations

    @property
    def right_body_ids_isaac(self) -> list[int]:
        """Isaac Lab body indices for right hand (matching stored body position order)."""
        return self._right_body_ids_isaac

    @property
    def left_body_ids_isaac(self) -> list[int]:
        """Isaac Lab body indices for left hand (matching stored body position order)."""
        return self._left_body_ids_isaac
