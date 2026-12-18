"""The per-frame tracking solve.

A gravity-on copy of the scene, with every collision and actuator off, is pulled onto the per-frame targets by the
soft equality constraints of the IK model. Each frame: move the targets, let the constraint solver settle, project
onto the joint limits, apply the prior's slew limit, then record the raw configuration and diagnostics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from dexengine.retarget.ik.inputs import FINGERS, Keypoints
from dexengine.retarget.ik.model import LimitSets, Tracked
from dexengine.retarget.ik.posture import PosturePrior

SETTLE_STEPS = 30
INIT_SETTLE_STEPS = 300
RESETTLE_STEPS = max(5, SETTLE_STEPS // 2)
SETTLE_MIN_STEPS = 4
SETTLE_TOL_Q = 5e-5
VIOLATION_RESETTLE = 1e-9
MULTISTART_ROTATIONS = ((math.pi / 2, 0.0, 0.0), (0.0, math.pi / 2, 0.0), (0.0, 0.0, math.pi / 2))
MULTISTART_MARGIN = 0.02
MULTISTART_SKIP_M = 0.012


@dataclass
class RawSolve:
    """Per raw frame records of the solve."""

    qpos: np.ndarray  # (T, nq)
    contact_pos: np.ndarray  # (T, 10, 3) world positions of the rig's track_hand sites (scene model)
    palm_err: dict[str, np.ndarray]
    tip_err: np.ndarray  # (T, 10)
    viol_pre: np.ndarray  # (T,)
    viol_final: np.ndarray  # (T,)
    multistart_choice: int


class Tracker:
    """Runs the solve of one clip on a compiled IK model."""

    def __init__(
        self,
        ik: mujoco.MjModel,
        scene: mujoco.MjModel,
        tracked: list[Tracked],
        mocap: np.ndarray,
        kp: Keypoints,
        limits: LimitSets,
        prior: PosturePrior | None,
        hinges: list[tuple[int, np.ndarray]],
        sides: tuple[str, ...],
    ):
        self.m, self.scene = ik, scene
        self.tracked, self.mocap = tracked, mocap
        if len(tracked) != len(mocap):
            raise ValueError("Each tracked site needs one mocap target")
        self._target_cols = np.array([tr.col for tr in tracked], dtype=np.intp)
        self._target_ids = slice(None) if np.array_equal(mocap, np.arange(ik.nmocap)) else mocap
        self.kp, self.limits, self.prior, self.hinges, self.sides = kp, limits, prior, hinges, sides
        self.site_ids = [mujoco.mj_name2id(ik, mujoco.mjtObj.mjOBJ_SITE, tr.site) for tr in tracked]
        self.track_hand = [
            mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_SITE, f"track_hand_{s}_{f}_tip")
            for s in ("right", "left")
            for f in FINGERS
        ]

    # --- one physics step and its pieces -------------------------------------------------------------------------
    def set_targets(self, d: mujoco.MjData, t: int) -> None:
        """Move every target mocap body to its entity's frame-t reference pose (quaternion as stored)."""
        ref = self.kp.ref[t, self._target_cols]
        d.mocap_pos[self._target_ids] = ref[:, :3]
        d.mocap_quat[self._target_ids] = ref[:, 3:7]

    def impose_hinges(self, d: mujoco.MjData, t: int) -> None:
        """Overwrite each articulated-object hinge angle with its frame-t reference."""
        for adr, angles in self.hinges:
            d.qpos[adr] = angles[t]

    def settle(self, d: mujoco.MjData, t: int, steps: int, q_prev: np.ndarray | None) -> None:
        """Up to `steps` physics steps toward the frame-t targets, stopping early once `qpos` converges."""
        q, model, prior = d.qpos, self.m, self.prior
        first = min(SETTLE_MIN_STEPS - 1, steps)
        if first and prior is None and not self.hinges:
            # These unobserved steps have no per-step callbacks or convergence check.
            mujoco.mj_step(model, d, nstep=first)
        else:
            first = 0
        prev = q.copy()
        for step_i in range(first, steps):
            if step_i + 1 >= SETTLE_MIN_STEPS:
                prev[:] = q
            if prior is not None:
                prior.write(d, t, q_prev)
            mujoco.mj_step(model, d)
            if self.hinges:
                self.impose_hinges(d, t)
            if step_i + 1 >= SETTLE_MIN_STEPS and np.abs(q - prev).max() < SETTLE_TOL_Q:
                break

    # --- frame-0 start ---------------------------------------------------------------------------------------------
    def _init_palm_slides(self, q: np.ndarray, ref0: np.ndarray) -> None:
        """Place each floating hand's 3 translation slide joints right at frame-0 palm target (exact world axis)."""
        d0 = mujoco.MjData(self.m)
        d0.qpos[:] = q
        mujoco.mj_kinematics(self.m, d0)
        for tr, sid in zip(self.tracked, self.site_ids, strict=True):
            if tr.kind != "palm" or tr.side is None:
                continue
            jids = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{tr.side}_pos_{a}") for a in "xyz"]
            if min(jids) < 0:
                continue
            if any(self.m.jnt_type[j] != mujoco.mjtJoint.mjJNT_SLIDE for j in jids):
                continue
            axes = np.vstack([d0.xaxis[j] for j in jids])  # (3, 3) world unit axis per slide joint
            if abs(float(np.linalg.det(axes))) < 1e-3:
                continue
            delta_world = ref0[tr.col, :3] - d0.site_xpos[sid]
            dq = np.linalg.solve(axes.T, delta_world)
            for j, val in zip(jids, dq, strict=True):
                q[int(self.m.jnt_qposadr[j])] += float(val)

    def start_state(self) -> np.ndarray:
        """Frame-0 configuration with every object and floating hand placed at its frame-0 pose."""
        q = np.zeros(self.m.nq)
        ref0 = self.kp.ref[0]
        for tr in self.tracked:
            if tr.site.startswith("extra_object_"):
                j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{tr.site}_joint")
                if j >= 0:
                    a = int(self.m.jnt_qposadr[j])
                    q[a : a + 7] = ref0[tr.col]
        objects = [tr for tr in self.tracked if tr.site in ("right_object", "left_object")]
        placed = []
        for tr in objects:
            b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, tr.site)
            j = int(self.m.body_jntadr[b]) if b >= 0 and self.m.body_jntnum[b] > 0 else -1
            if j >= 0 and self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                a = int(self.m.jnt_qposadr[j])
                q[a : a + 7] = ref0[tr.col]
                placed.append(tr)
        if len(placed) != len(objects):
            if len(objects) == 2:
                q[-14:-7] = ref0[objects[0].col]
                q[-7:] = ref0[objects[1].col]
            elif len(objects) == 1:
                q[-7:] = ref0[objects[0].col]
        for adr, angles in self.hinges:
            q[adr] = angles[0]
        self._init_palm_slides(q, ref0)
        return q

    def _rot_addresses(self) -> list[tuple[int, int, int]]:
        out = []
        for s in self.sides:
            ids = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_rot_{a}") for a in "xyz"]
            if min(ids) >= 0:
                out.append(tuple(int(self.m.jnt_qposadr[j]) for j in ids))
        return out

    def _probe_with_data(self, q0: np.ndarray) -> tuple[float, mujoco.MjData]:
        d = mujoco.MjData(self.m)
        d.qpos[:] = q0
        d.qvel[:] = 0.0
        d.qacc_warmstart[:] = 0.0
        self.set_targets(d, 0)
        self.settle(d, 0, INIT_SETTLE_STEPS, None)
        mujoco.mj_kinematics(self.m, d)
        dist = [
            np.linalg.norm(d.site_xpos[sid] - self.kp.ref[0, tr.col, :3])
            for tr, sid in zip(self.tracked, self.site_ids, strict=True)
            if tr.kind in ("palm", "tip")
        ]
        return float(np.mean(dist)), d

    def _multistart_settled(self, q0: np.ndarray) -> tuple[np.ndarray, int, list[float], mujoco.MjData]:
        """Pick the frame-0 start and return its already-settled MjData so run() skips redoing INIT_SETTLE_STEPS."""
        s0, d0 = self._probe_with_data(q0)
        if s0 < MULTISTART_SKIP_M:
            return q0, 0, [s0], d0
        rots = self._rot_addresses()
        cands = [q0]
        probed = [(s0, d0)]
        if rots:
            for angles in MULTISTART_ROTATIONS:
                c = q0.copy()
                for adr in rots:
                    c[list(adr)] = angles
                cands.append(c)
                probed.append(self._probe_with_data(c))
        scores = [s for s, _ in probed]
        best = 0
        for i in range(1, len(cands)):
            if scores[i] < scores[best] - MULTISTART_MARGIN:
                best = i
        return cands[best], best, scores, probed[best][1]

    def multistart(self, q0: np.ndarray) -> tuple[np.ndarray, int, list[float]]:
        """Pick the frame-0 start among the plain start and three base-rotation alternatives."""
        q_best, best, scores, _ = self._multistart_settled(q0)
        return q_best, best, scores

    # --- the solve -------------------------------------------------------------------------------------------------
    def run(self) -> RawSolve:
        T, m = self.kp.T, self.m
        _q_start, choice, scores, d = self._multistart_settled(self.start_state())
        if choice:
            print(f"[IK] multistart: alternative start {choice} wins (scores {np.round(scores, 4).tolist()})")
        ds = mujoco.MjData(self.scene)
        qpos = np.zeros((T, m.nq))
        cpos = np.zeros((T, 10, 3))
        palm = {s: np.full(T, np.nan) for s in ("right", "left")}
        tips = np.full((T, 10), np.nan)
        # The site errors are diagnostics. Keep the physics and convergence
        # tests sequential, but compute all the distances after the solve.
        site_ids = np.asarray(self.site_ids, dtype=np.intp)
        site_pos = np.empty((T, len(site_ids), 3))
        hand_ids = np.asarray(self.track_hand, dtype=np.intp)
        present = np.flatnonzero(hand_ids >= 0)
        hand_ids = hand_ids[present]
        v_pre, v_fin = np.zeros(T), np.zeros(T)
        q_prev = None
        for t in range(T):
            if t > 0:
                self.set_targets(d, t)
                self.settle(d, t, SETTLE_STEPS, q_prev)
            v_pre[t] = self.limits.violation(d.qpos)
            self.limits.project(d.qpos)
            if v_pre[t] > VIOLATION_RESETTLE:
                self.settle(d, t, RESETTLE_STEPS, q_prev)
                self.limits.project(d.qpos)
            if self.prior is not None:
                if q_prev is not None:
                    self.prior.slew(d.qpos, q_prev)
                self.limits.project(d.qpos)
            mujoco.mj_kinematics(m, d)
            site_pos[t] = d.site_xpos[site_ids]
            v_fin[t] = self.limits.violation(d.qpos)
            qpos[t] = d.qpos
            if self.prior is not None:
                q_prev = qpos[t]
            if present.size:
                ds.qpos[:] = d.qpos
                mujoco.mj_kinematics(self.scene, ds)
                cpos[t, present] = ds.site_xpos[hand_ids]
        errors = np.linalg.norm(site_pos - self.kp.ref[:, self._target_cols, :3], axis=-1)
        for i, tr in enumerate(self.tracked):
            if tr.kind == "palm":
                palm[tr.side][:] = errors[:, i]
            elif tr.kind == "tip":
                tips[:, (0 if tr.side == "right" else 5) + tr.finger] = errors[:, i]
        return RawSolve(qpos, cpos, palm, tips, v_pre, v_fin, choice)
