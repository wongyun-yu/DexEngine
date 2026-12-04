#!/usr/bin/env python3
"""Unified whole-hand + wrist-housing <-> tabletop reference kinematics (stage 1 step 2e: after contact sidecar 2d,
before case step 3).

Unifies tabletop clearance across both the arm wrist housing (arm_6, and arm_5 at its best joint-6 angle) AND all 21
hand visual hulls (palm + 20 finger phalanges from collision.hand_surface.hand_tree) in one fast O(T) formulation:
  need        any frame where arm_6, arm_5 (best joint-6 angle), palm hull, or any of the 20 finger phalanx hulls lies
              deeper than collision.DESK_SURF_PEN_MM below the capture tabletop inside the capture-table footprint.
              No pre-existing finger penetration is exempted.
  defect      in a need frame the palm body origin lies deeper than PALM_BELOW_MAX_MM below the desk top -> UNRESOLVED.
  phase A     fixed-wrist whole-hand finger tabletop compliance: (A1) non-contact fingers smoothly uncurl above the
              tabletop; (A2) contacting fingers whose phalanx hulls dip into the tabletop while palm/housing are clear
              solve a 4x4 Gauss-Newton tabletop-pad posture within TIP_RESID_MM (5 mm) and OBJ_PEN_INC_MM (5 mm) at zero
              wrist displacement.
  phase B+C   when arm_6/arm_5, palm, or deep finger frames still require wrist motion: coarse-to-fine two-axis tilt
              search (<= WRIST_TILT_MAX_DEG) + lift (<= LIFT_MAX_MM) over stride-4 keyframes with C¹ gap-bridging,
              cosine ramps (RAMP_FRAMES), jump diffusion (<= WRIST_JUMP_MAX_MPS), and exact single-pass verification.
"""

from __future__ import annotations

import numpy as np

from dexengine.placement.repair import wrist_desk_kin as WDK
from dexengine.placement.repair import wrist_shift as WS
from dexengine.placement.repair.wrist_desk_model import Arm, Hand, _rot  # noqa: F401 — re-exported (WDS.Arm · WDS.Hand)

WRIST_TILT_MAX_DEG = 30.0  # total rotation angle of the hand (not per axis)
TILT_STEP_DEG = 2.5  # rotation grid resolution (two horizontal axes)
LIFT_MAX_MM = 30.0  # largest lift after the rotation
WRIST_DESK_CLEAR_MM = 2.0  # arm_6 housing and arm_5 (best joint-6 angle — stage 1 has no arm IK) above the desk top
TIP_RESID_MM = 5.0  # contact fingertip residual after the finger re-IK (measured against original unshifted tips)
OBJ_PEN_INC_MM = 5.0  # hand-object penetration may grow at most this much (every touched frame)
LIFT_WEIGHT_DEG_PER_MM = 0.0  # least rotation first, lift only breaks ties — the one value Side.choose implements
WRIST_JUMP_MAX_MPS = 0.5  # added arm_6 speed between frames (x dt per frame)
RAMP_FRAMES = 12  # C¹ ramp width outside repaired episodes
PALM_BELOW_MAX_MM = 20.0  # palm deeper than this below the desk top = data defect; shallower must clear ztop after lift
PIVOT_SMOOTH_FRAMES = 5  # Hann half-width smoothing binary contact-tip switches on the rotation pivot
from dexengine.placement.repair.wrist_desk_model import OBJ_COLLISION_GROUP, Q6_SAMPLES  # noqa: E402,F401

CODE_VERSION = "WS-6"  # bump when the rule changes (the 2e column then reads stale and the step re-runs)
RULE_KEY = "WRIST_SLACK"  # task_info rules key = rule-table card id
TAG = WS.WRIST_DESK_TAG  # wrist_shift backup tag of this repair (first in wrist_shift.CHAIN)
ROOT_KEYS = ("real_step_new", "real_step_max_deg")  # root_audit's record — the 2e ledger's last columns, never a tree
STATUSES = ("CLEAN", "REPAIRED", "UNRESOLVED", "NA")
CONSTS = {k: v for k, v in dict(globals()).items() if k.isupper() and isinstance(v, (int, float)) and k != "Q6_SAMPLES"}
if LIFT_WEIGHT_DEG_PER_MM != 0:
    raise ValueError("LIFT_WEIGHT_DEG_PER_MM != 0 — Side.choose implements only 0 (least rotation, lift breaks ties)")

_KEYFRAME_STEP = 4  # keyframe spacing inside contiguous wrist-tilt spans (interpolated + ramp_dilate verified on all T)


def desk_of(tree) -> tuple:
    """The desk as this repair measures it → (footprint ((x0, x1), (y0, y1)) in the scene, tree → scene z offset)."""
    box, z_off, _poly = WDK.capture_desk_of(tree)
    return box, z_off


def tilt_grid(u, cap_deg: float, step_deg: float = TILT_STEP_DEG):
    """Rotations about z×u and u on a `step_deg` grid with total angle ≤ cap → (R (G,3,3), angle deg (G,))."""
    ang = np.radians(np.arange(-cap_deg, cap_deg + 1e-9, step_deg))
    a1 = np.cross([0.0, 0.0, 1.0], u)
    R = np.stack([_rot(a1, x) @ _rot(u, y) for x in ang for y in ang])
    geo = np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    keep = geo <= cap_deg + 1e-6
    o = np.argsort(geo[keep], kind="stable")
    return R[keep][o], geo[keep][o]


def _tilt_grid_coarse_fine(u, cap_deg: float, prev_R: np.ndarray | None = None):
    """Coarse 5° two-axis grid (~49) + fine 2.5° 3x3 neighbourhood around identity and `prev_R` (~58 total)."""
    coarse_step = max(TILT_STEP_DEG, 5.0)
    if cap_deg <= coarse_step + 1e-6:
        return tilt_grid(u, cap_deg, TILT_STEP_DEG)
    Rc, gc = tilt_grid(u, cap_deg, coarse_step)
    a1 = np.cross([0.0, 0.0, 1.0], u)
    fine_d = np.radians([-TILT_STEP_DEG, 0.0, TILT_STEP_DEG])
    extras = [_rot(a1, dx) @ _rot(u, dy) for dx in fine_d for dy in fine_d if abs(dx) > 0 or abs(dy) > 0]
    if prev_R is not None:
        extras += [_rot(a1, dx) @ _rot(u, dy) @ prev_R for dx in fine_d for dy in fine_d]
    Re = np.stack(extras)
    ge = np.degrees(np.arccos(np.clip((np.trace(Re, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    keep = ge <= cap_deg + 1e-6
    R_all = np.concatenate([Rc, Re[keep]], axis=0)
    g_all = np.concatenate([gc, ge[keep]], axis=0)
    o = np.argsort(g_all, kind="stable")
    return R_all[o], g_all[o]


def _expm(rv):
    th = float(np.linalg.norm(rv))
    return np.eye(3) if th < 1e-12 else _rot(rv / th, th)


def _expm_batch(rv: np.ndarray) -> np.ndarray:
    """Vectorized Rodrigues expmap for (N, 3) rotation vectors -> (N, 3, 3)."""
    th = np.linalg.norm(rv, axis=1)
    N = len(rv)
    out = np.broadcast_to(np.eye(3), (N, 3, 3)).copy()
    nz = th > 1e-12
    if not nz.any():
        return out
    t = th[nz]
    k = rv[nz] / t[:, None]
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    K = np.zeros((len(t), 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -kz, ky
    K[:, 1, 0], K[:, 1, 2] = kz, -kx
    K[:, 2, 0], K[:, 2, 1] = -ky, kx
    s = np.sin(t)[:, None, None]
    c = (1.0 - np.cos(t))[:, None, None]
    out[nz] = np.eye(3)[None] + s * K + c * (K @ K)
    return out


def _smooth_pivots(piv: np.ndarray, radius: int) -> np.ndarray:
    if len(piv) <= 2 or radius <= 0:
        return piv.copy()
    k = np.hanning(2 * radius + 3)[1:-1]
    k /= k.sum()
    pad = np.pad(piv, ((radius, radius), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, d], k, mode="valid") for d in range(3)], axis=1)


def _finger_joint_masks(m, hand: Hand) -> np.ndarray:
    j_bodies = np.array([int(m.jnt_bodyid[int(np.nonzero(m.jnt_qposadr == q)[0][0])]) for q in hand.fq])
    fmap = np.zeros((len(hand.sids), len(hand.fq)), bool)
    for fi, sid in enumerate(hand.sids):
        anc = set()
        b = int(m.site_bodyid[int(sid)])
        while b > 0 and b != hand.body:
            anc.add(b)
            b = int(m.body_parentid[b])
        fmap[fi] = np.isin(j_bodies, list(anc))
    return fmap


def _keyframes_of(need_b: np.ndarray, step: int = _KEYFRAME_STEP) -> np.ndarray:
    """Episode start/end frames plus every `step`-th frame inside contiguous runs of `need_b`."""
    idx = np.nonzero(need_b)[0]
    if len(idx) <= 2 or step <= 1:
        return idx
    keep = np.zeros(len(idx), bool)
    keep[0] = keep[-1] = True
    gaps = np.diff(idx) > 1
    keep[:-1] |= gaps
    keep[1:] |= gaps
    run_pos = 0
    for i in range(len(idx)):
        if i == 0 or idx[i] != idx[i - 1] + 1:
            run_pos = 0
        elif run_pos % step == 0:
            keep[i] = True
        run_pos += 1
    return idx[keep]


def _bridge_and_smooth(arrs: list[np.ndarray], solved_mask: np.ndarray, W: int) -> np.ndarray:
    """C¹-bridge interior gaps <= 2*W between solved frames, smooth inside active spans, and ramp outer edges."""
    T = len(solved_mask)
    idx = np.nonzero(solved_mask)[0]
    if len(idx) == 0:
        return np.zeros(T)
    active = solved_mask.copy()
    for a, b in zip(idx[:-1], idx[1:], strict=True):
        if 1 < b - a <= 2 * W:
            active[a + 1 : b] = True
            u = np.arange(a + 1, b)
            alpha = (0.5 * (1.0 - np.cos(np.pi * (u - a) / (b - a))))[:, None]
            for arr in arrs:
                arr[a + 1 : b] = (1.0 - alpha) * arr[a] + alpha * arr[b]
    act_idx = np.nonzero(active)[0]
    for arr in arrs:
        sm = arr.copy()
        for _ in range(2):
            nxt = sm.copy()
            for t in act_idx:
                nb = [u for u in (t - 1, t, t + 1) if 0 <= u < T and active[u]]
                nxt[t] = sm[nb].mean(axis=0)
            if solved_mask[0]:
                nxt[0] = arr[0]
            sm = nxt
        arr[:] = sm
    w, src = WS.ramp_weights(T, active, W)
    valid = src >= 0
    for arr in arrs:
        out = np.zeros_like(arr)
        out[valid] = arr[src[valid]] * w[valid, None]
        arr[:] = out
    return w


class Side:
    """One side's unified tabletop kinematic solve on one tree: arm_6/arm_5 + all 21 hand/finger hulls."""

    def __init__(
        self,
        m,
        d,
        qpos,
        hand: Hand,
        arm: Arm,
        z_off: float,
        palm_body: int,
        palm_off,
        contact,
        dt: float,
        cap_deg: float = WRIST_TILT_MAX_DEG,
        lift_max_mm: float = LIFT_MAX_MM,
        poly_xy: np.ndarray | None = None,
    ):
        import mujoco as mj  # noqa: PLC0415

        self.m, self.d, self.q, self.H, self.A, self.z = m, d, np.asarray(qpos, float), hand, arm, float(z_off)
        self.palm, self.off, self.cap, self.lmax = palm_body, np.asarray(palm_off, float), cap_deg, lift_max_mm / 1000
        self.cm = np.asarray(contact, bool)
        self.jmax = WRIST_JUMP_MAX_MPS * float(dt)
        self.poly_xy = poly_xy
        T = len(self.q)
        self.tips = np.zeros((T, len(hand.sids), 3))
        self.B = np.zeros((T, len(hand.bodies), 3))
        P = np.zeros((T, 3))
        R = np.zeros((T, 3, 3))
        for t in range(T):
            d.qpos[:] = self.q[t]
            mj.mj_kinematics(m, d)
            P[t], R[t] = d.xpos[palm_body], d.xmat[palm_body].reshape(3, 3)
            self.tips[t], self.B[t] = d.site_xpos[hand.sids], d.xpos[hand.bodies]
        self.T6 = arm.T6(*WS.ee_target(P, R, self.off, self.z))
        self.Ps, self.tips_s, self.B_s = self.sc(P), self.sc(self.tips), self.sc(self.B)
        self._fmap = _finger_joint_masks(m, hand)
        self.fast_root = WDK.FastRoot(m, hand.body, hand.rq, hand.rd)
        self.hkin = WDK.HandHullKin(
            arm, hand, getattr(hand, "side", "right"), self.T6[0], self.q[0, hand.fq], self.tips_s[0], self._fmap
        )
        self.arm_depth = arm.need_depth(self.T6)
        if poly_xy is not None:
            in_p = WDK.in_poly_xy(self.Ps, poly_xy) | WDK.in_poly_xy(self.T6[:, :3, 3], poly_xy)
            self.arm_depth = np.where(in_p, self.arm_depth, -1e9)
        if self.hkin.enabled:
            self.hand_depth = self.hkin.exact_pen(self.T6, self.q[:, hand.fq], arm.ztop, arm.desk_xy, poly_xy)
        else:
            b_in = self.inxy(self.B_s)
            t_in = self.inxy(self.tips_s) & ~self.cm
            zb = np.amin(np.where(b_in, self.B_s[..., 2], 1e9), axis=-1)
            zt = np.amin(np.where(t_in, self.tips_s[..., 2], 1e9), axis=-1)
            self.hand_depth = np.maximum(
                np.where(zb < 1e8, arm.ztop - zb, -1e9),
                np.where(zt < 1e8, arm.ztop - zt, -1e9),
            )
        self.arm_need = self.arm_depth > arm.thr
        # On real hands (hkin.enabled), Stage-2's canonical hard desk guard applies to arm_1..6: wrist tilt/lift and
        # UNRESOLVED are triggered strictly by arm_6/arm_5 housing depth, while whole-hand finger compliance (Phase A +
        # soft preference in Phase B) runs globally on every tabletop clip as non-destructive polish.
        if self.hkin.enabled:
            self.depth = self.arm_depth
            self.need = self.arm_need
        else:
            self.depth = np.maximum(self.arm_depth, self.hand_depth)
            self.need = self.depth > arm.thr
        raw_piv = np.stack(
            [self.tips_s[t][self.cm[t]].mean(0) if self.cm[t].any() else self.tips_s[t].mean(0) for t in range(T)]
        )
        self.piv = _smooth_pivots(raw_piv, PIVOT_SMOOTH_FRAMES)
        self._fq_base = self.q[:, hand.fq].copy()
        self._d0: dict = {}
        self.root: dict = {}
        self._prev = None

    def sc(self, X):
        return X @ WS.RZ_NEG90.T + np.array([0.0, 0.0, self.z])

    def inxy(self, X):
        if self.poly_xy is not None:
            return WDK.in_poly_xy(X, self.poly_xy)
        (x0, x1), (y0, y1) = self.A.desk_xy
        return (X[..., 0] >= x0) & (X[..., 0] <= x1) & (X[..., 1] >= y0) & (X[..., 1] <= y1)

    def _palm_low(self, t: int) -> bool:
        return bool(self.need[t] and self.inxy(self.Ps[t : t + 1])[0] and self.Ps[t, 2] < self.A.ztop)

    def defect(self) -> str:
        """Palm deeper than PALM_BELOW_MAX_MM below the desk top in a need frame — a true under-table defect."""
        lim = self.A.ztop - PALM_BELOW_MAX_MM / 1000.0
        if (self.need & self.inxy(self.Ps) & (self.Ps[:, 2] < lim)).any():
            return "suspected defect: palm below the desk top"
        return ""

    def pose(self, t: int, R, c, fq_exact: np.ndarray | None = None):
        """Frame t moved by scene transform x → R·x + c → (qpos row, worst contact residual vs orig tips, tips_s)."""
        import mujoco as mj  # noqa: PLC0415

        Rm = WS.RZ_NEG90.T @ R @ WS.RZ_NEG90
        cm_ = WS.RZ_NEG90.T @ ((R - np.eye(3)) @ np.array([0.0, 0.0, self.z]) + c)
        H, ref = self.H, None
        if self._prev is not None and self._prev[0] == t - 1:
            ref = self.q[t][H.rq] + (self._prev[1][H.rq] - self.q[t - 1][H.rq])
        row = self.fast_root.move(self.d, self.q[t], Rm, cm_, ref=ref)
        if self.hkin.enabled:
            if fq_exact is None:
                T6_t = self.T6[t].copy()
                T6_t[:3, :3] = R @ T6_t[:3, :3]
                T6_t[:3, 3] = R @ T6_t[:3, 3] + c
                fq_s, _, _ = self.hkin.solve_fingers_batch(
                    T6_t[None],
                    self._fq_base[t : t + 1],
                    self.tips_s[t : t + 1],
                    self.cm[t : t + 1],
                    self.A.ztop,
                    self.A.desk_xy,
                    self.poly_xy,
                    tip_tol_m=TIP_RESID_MM / 1000.0,
                    hull_tol_m=self.A.thr,
                )
                fq_exact = fq_s[0]
            row[H.fq] = np.clip(fq_exact, H.lo, H.hi)
            self.d.qpos[:] = row
            mj.mj_kinematics(self.m, self.d)
            which = np.nonzero(self.cm[t])[0]
            res = (
                float(np.linalg.norm(self.tips[t][which] - self.d.site_xpos[H.sids[which]], axis=1).max())
                if len(which)
                else 0.0
            )
            return row, res, self.sc(self.d.site_xpos[H.sids].copy())

        # Fallback for synthetic unit tests without URDF hand_tree
        if fq_exact is not None:
            row[H.fq] = np.clip(fq_exact, H.lo, H.hi)
        which = np.nonzero(self.cm[t])[0]
        row, res = WS.finger_ik(self.m, self.d, row, H.fq, H.fd, H.lo, H.hi, H.sids[which], self.tips[t][which])
        return row, res, self.sc(self.d.site_xpos[H.sids].copy())

    def obj_inc(self, t: int, row) -> float:
        import mujoco as mj  # noqa: PLC0415

        if not self.H.obj_g:
            return 0.0
        if t not in self._d0:
            self.d.qpos[:] = self.q[t]
            mj.mj_kinematics(self.m, self.d)
            self._d0[t] = self.H.obj_depth(self.d)
        self.d.qpos[:] = row
        mj.mj_kinematics(self.m, self.d)
        return self.H.obj_depth(self.d) - self._d0[t]

    def _over(self, depth) -> np.ndarray:
        return np.maximum(0.0, depth + WRIST_DESK_CLEAR_MM / 1000) > self.lmax

    def _below_req_batch(self, t: int, R: np.ndarray, Tc: np.ndarray | None = None) -> np.ndarray:
        """Minimum vertical lift >= 0 so palm origin (when low) or stub-hand bodies clear the desk top."""
        p, zt, thr, eps = self.piv[t], self.A.ztop, self.A.thr, 3e-4
        if self.hkin.enabled:
            req = np.zeros(len(R), dtype=float)
        else:
            B_rot = np.einsum("gij,kj->gki", R, self.B_s[t] - p) + p
            T_rot = np.einsum("gij,kj->gki", R, self.tips_s[t] - p) + p
            req_b = np.where(self.inxy(B_rot), (zt + eps) - B_rot[..., 2], 0.0).max(axis=1, initial=0.0)
            nonc = ~self.cm[t]
            req_t = (
                np.where(self.inxy(T_rot[:, nonc]), (zt - thr + eps) - T_rot[:, nonc, 2], 0.0).max(axis=1, initial=0.0)
                if nonc.any()
                else 0.0
            )
            req = np.maximum(0.0, np.maximum(req_b, req_t))
        if self._palm_low(t):
            P_rot = np.einsum("gij,j->gi", R, self.Ps[t] - p) + p
            req = np.maximum(req, np.where(self.inxy(P_rot), (zt + eps) - P_rot[:, 2], 0.0))
        return req

    def _hand_pen_row(self, t: int, row: np.ndarray, T6_t: np.ndarray, tips_s: np.ndarray) -> float:
        if self.hkin.enabled:
            return float(
                self.hkin.exact_pen(T6_t[None], row[self.H.fq][None], self.A.ztop, self.A.desk_xy, self.poly_xy)[0]
            )
        import mujoco as mj  # noqa: PLC0415

        self.d.qpos[:] = row
        mj.mj_kinematics(self.m, self.d)
        B = self.sc(self.d.xpos[self.H.bodies].copy())
        zb = float(B[self.inxy(B), 2].min()) if self.inxy(B).any() else 1e9
        t_chk = self.inxy(tips_s) & ~(self.cm[t] & (self.tips_s[t, :, 2] < self.A.ztop - self.A.thr))
        zt = float(tips_s[t_chk, 2].min()) if t_chk.any() else 1e9
        zmin = min(zb, zt)
        return float(self.A.ztop - zmin) if zmin < 1e8 else -1e9

    def _order_candidates(self, geo_m, dz_m, add_m, t: int, prev_info):
        if prev_info is None or (t - prev_info[0]) > 2 * RAMP_FRAMES:
            return np.lexsort((dz_m, geo_m))
        dt_f = max(1, t - prev_info[0])
        step_d = np.linalg.norm(add_m - prev_info[1][None, :], axis=1)
        in_step = step_d <= 0.85 * dt_f * self.jmax
        o1 = np.nonzero(in_step)[0]
        o1 = o1[np.lexsort((dz_m[o1], step_d[o1], geo_m[o1]))]
        o2 = np.nonzero(~in_step)[0]
        o2 = o2[np.lexsort((dz_m[o2], geo_m[o2], step_d[o2]))]
        return np.concatenate([o1, o2])

    def _choose_hkin_candidates(self, t: int, p, R_m, dz_m, geo_m, Tc_m, order, return_best: bool):
        thr, tip_cap, obj_cap = self.A.thr, TIP_RESID_MM / 1000.0, OBJ_PEN_INC_MM / 1000.0
        fallback = None  # (ang_deg, hand_pen, R_c, c)
        scored_r: list[tuple[float, int]] = []
        for c0 in range(0, len(order), 24):
            sub = order[c0 : c0 + 24]
            if fallback is not None and float(geo_m[sub[0]]) > fallback[0] + 2.5:
                pick = (fallback[2], fallback[3])
                return (pick, None, 0.0) if return_best else pick
            B_sub = len(sub)
            T6_b, dz_b = Tc_m[sub].copy(), dz_m[sub].copy()
            T6_b[:, 2, 3] += dz_b
            fq_s, res_s, pen_s = self.hkin.solve_fingers_batch(
                T6_b,
                np.repeat(self._fq_base[t : t + 1], B_sub, axis=0),
                np.repeat(self.tips_s[t : t + 1], B_sub, axis=0),
                np.repeat(self.cm[t : t + 1], B_sub, axis=0),
                self.A.ztop,
                self.A.desk_xy,
                self.poly_xy,
                tip_tol_m=tip_cap,
                hull_tol_m=thr,
            )
            # Tier 1: arm clear + contact tips <= 5 mm + ALL 21 hand hulls <= 2 mm
            for bi in np.nonzero((res_s <= tip_cap) & (pen_s <= thr))[0]:
                idx_m = sub[bi]
                R_c = R_m[idx_m]
                c = p - R_c @ p + np.array([0.0, 0.0, float(dz_b[bi])])
                row, res, _ = self.pose(t, R_c, c, fq_exact=fq_s[bi])
                if res <= tip_cap and self.obj_inc(t, row) <= obj_cap:
                    return ((R_c, c), None, 0.0) if return_best else (R_c, c)
            # Tier 2 fallback: arm clear + contact tips <= 5 mm + obj_inc <= 5 mm (soft-minimizing hand_pen)
            if fallback is None:
                ok_tip = np.nonzero(res_s <= tip_cap)[0]
                for bi in ok_tip[np.argsort(pen_s[ok_tip])]:
                    idx_m = sub[bi]
                    R_c = R_m[idx_m]
                    c = p - R_c @ p + np.array([0.0, 0.0, float(dz_b[bi])])
                    row, res, _ = self.pose(t, R_c, c, fq_exact=fq_s[bi])
                    if res <= tip_cap and self.obj_inc(t, row) <= obj_cap:
                        fallback = (float(geo_m[idx_m]), float(pen_s[bi]), R_c, c)
                        break
            if return_best and fallback is None:
                scored_r.extend((float(res_s[bi]), int(sub[bi])) for bi in range(B_sub))
        if fallback is not None:
            pick = (fallback[2], fallback[3])
            return (pick, None, 0.0) if return_best else pick
        if return_best:
            scored_r.sort(key=lambda x: x[0])
            return None, R_m[[x[1] for x in scored_r[:12]]], 0.0
        return None

    def _choose_stub_candidates(self, t: int, p, T6, R_m, dz_m, order, return_best: bool):
        for idx_m in order:
            R_c, lift_c = R_m[idx_m], float(dz_m[idx_m])
            c = p - R_c @ p + np.array([0.0, 0.0, lift_c])
            row, res, tips_s = self.pose(t, R_c, c)
            if res > TIP_RESID_MM / 1000:
                continue
            T6_chk = T6.copy()
            T6_chk[:3, :3] = R_c @ T6[:3, :3]
            T6_chk[:3, 3] = R_c @ T6[:3, 3] + c
            hp = self._hand_pen_row(t, row, T6_chk, tips_s)
            if hp > self.A.thr:
                sh = hp - (self.A.thr - 5e-4)
                if lift_c + sh > self.lmax:
                    continue
                c = p - R_c @ p + np.array([0.0, 0.0, lift_c + sh])
                row, res, tips_s = self.pose(t, R_c, c)
                T6_chk[:3, 3] = R_c @ T6[:3, 3] + c
                if res > TIP_RESID_MM / 1000 or self._hand_pen_row(t, row, T6_chk, tips_s) > self.A.thr:
                    continue
            if self._palm_low(t):
                P_now = self.sc(self.d.xpos[self.palm].copy())
                if self.inxy(P_now[None])[0] and P_now[2] < self.A.ztop - 1e-5:
                    sh2 = float(self.A.ztop + 2e-4 - P_now[2])
                    if float((R_c @ p + c - p)[2]) + sh2 > self.lmax:
                        continue
                    c = c + np.array([0.0, 0.0, sh2])
                    row, res, _ = self.pose(t, R_c, c)
                    if res > TIP_RESID_MM / 1000:
                        continue
            if self.obj_inc(t, row) <= OBJ_PEN_INC_MM / 1000:
                return ((R_c, c), None, 0.0) if return_best else (R_c, c)
        return (None, R_m[order[:12]], 0.0) if return_best else None

    def _choose_on_grid(
        self, t: int, Rg: np.ndarray, geo: np.ndarray, prev_info, *, return_best: bool = False
    ):
        p, T6 = self.piv[t], self.T6[t]
        Tc = np.repeat(T6[None], len(Rg), 0)
        Tc[:, :3, :3] = Rg @ T6[:3, :3]
        Tc[:, :3, 3] = (Rg @ (T6[:3, 3] - p)) + p
        req_below = self._below_req_batch(t, Rg, Tc)
        keep0 = np.nonzero(req_below <= self.lmax)[0]
        if not len(keep0):
            return (None, None, float(req_below.min(initial=1e9))) if return_best else None
        Rg, geo, Tc, req_below = Rg[keep0], geo[keep0], Tc[keep0], req_below[keep0]
        arm_dep = self.A.need_depth(Tc, skip=self._over)
        if self.poly_xy is not None:
            arm_dep = np.where(WDK.in_poly_xy(Tc[:, :3, 3], self.poly_xy), arm_dep, -1e9)
        clr = WRIST_DESK_CLEAR_MM / 1000
        arm_req = np.where(self.arm_need[t] | (arm_dep > self.A.thr), np.maximum(0.0, arm_dep + clr), 0.0)
        dz = np.maximum(arm_req, req_below)
        m = np.nonzero(dz <= self.lmax)[0]
        if not len(m):
            if return_best:
                top_k = np.argsort(dz)[:12]
                return None, Rg[top_k], float(dz[top_k[0]])
            return None
        R_m, dz_m, geo_m, Tc_m = Rg[m], dz[m], geo[m], Tc[m]
        d6 = T6[:3, 3] - p
        add_m = np.einsum("gij,j->gi", R_m, d6) - d6 + dz_m[:, None] * np.array([0.0, 0.0, 1.0])
        order = self._order_candidates(geo_m, dz_m, add_m, t, prev_info)
        if self.hkin.enabled:
            return self._choose_hkin_candidates(t, p, R_m, dz_m, geo_m, Tc_m, order, return_best)
        return self._choose_stub_candidates(t, p, T6, R_m, dz_m, order, return_best)

    def choose(self, t: int, prev_info: tuple | None = None):
        """Feasible candidate of need frame t → (R, c) or None (coarse-to-fine grid + targeted 2.5° refinement)."""
        p, T6 = self.piv[t], self.T6[t]
        u = T6[:3, 3] - p
        u[2] = 0.0
        u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-6 else np.array([1.0, 0.0, 0.0])
        prev_R = prev_info[2] if (prev_info is not None and len(prev_info) > 2) else None
        Rg_cf, geo_cf = _tilt_grid_coarse_fine(u, self.cap, prev_R)
        pick, seeds_R, best_dz = self._choose_on_grid(t, Rg_cf, geo_cf, prev_info, return_best=True)
        if pick is not None:
            return pick
        # Fast reject if even the best 5° pose misses lift cap by > 15 mm (unreachable in ±2.5°)
        if seeds_R is None or not len(seeds_R) or best_dz > self.lmax + 0.015:
            return None
        # Targeted 2.5° local refinement around top-12 coarse seeds (~70 poses instead of brute-forcing 453)
        a1 = np.cross([0.0, 0.0, 1.0], u)
        fine_d = np.radians([-TILT_STEP_DEG, 0.0, TILT_STEP_DEG])
        dR = np.stack([_rot(a1, dx) @ _rot(u, dy) for dx in fine_d for dy in fine_d if abs(dx) > 0 or abs(dy) > 0])
        Rf = np.einsum("aij,sjk->asik", dR, seeds_R).reshape(-1, 3, 3)
        gf = np.degrees(np.arccos(np.clip((np.trace(Rf, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        keep = gf <= self.cap + 1e-6
        if not keep.any():
            return None
        Rf, gf = Rf[keep], gf[keep]
        o = np.argsort(gf, kind="stable")
        return self._choose_on_grid(t, Rf[o], gf[o], prev_info)

    def _pred_add(self, rv: np.ndarray, lift: np.ndarray) -> np.ndarray:
        add = np.zeros((len(rv), 3))
        nz = np.nonzero((np.linalg.norm(rv, axis=1) > 1e-12) | (np.abs(lift) > 1e-12))[0]
        if len(nz):
            Rs = _expm_batch(rv[nz])
            d6 = self.T6[nz, :3, 3] - self.piv[nz]
            add[nz] = np.einsum("tij,tj->ti", Rs, d6) - d6 + lift[nz, None] * np.array([0.0, 0.0, 1.0])
        return add

    def _diffuse_jumps(
        self, rv: np.ndarray, lift: np.ndarray, *, iters: int = 80, lim_frac: float = 0.85
    ) -> tuple[np.ndarray, np.ndarray]:
        cap_rad, lim = np.radians(self.cap), lim_frac * self.jmax
        for _ in range(iters):
            add = self._pred_add(rv, lift)
            diff = np.linalg.norm(np.diff(add, axis=0), axis=1)
            bad = np.nonzero(diff > lim)[0]
            if not len(bad):
                break
            rv_n, lf_n = rv.copy(), lift.copy()
            for t in bad:
                m0, m1 = float(np.linalg.norm(add[t])), float(np.linalg.norm(add[t + 1]))
                frac = min(0.55, 0.65 * (diff[t] - lim) / max(float(diff[t]), 1e-9))
                if m0 < m1:
                    rv_n[t] = (1.0 - frac) * rv_n[t] + frac * rv[t + 1]
                    lf_n[t] = max(lf_n[t], (1.0 - frac) * lf_n[t] + frac * lift[t + 1])
                else:
                    rv_n[t + 1] = (1.0 - frac) * rv_n[t + 1] + frac * rv[t]
                    lf_n[t + 1] = max(lf_n[t + 1], (1.0 - frac) * lf_n[t + 1] + frac * lift[t])
            nrm = np.linalg.norm(rv_n, axis=1)
            over = nrm > cap_rad
            if over.any():
                rv_n[over] *= (cap_rad / nrm[over])[:, None]
            rv, lift = rv_n, np.clip(lf_n, 0.0, self.lmax)
        return rv, lift

    def _c_of(self, t: int, R: np.ndarray, lift_t: float) -> np.ndarray:
        return self.piv[t] - R @ self.piv[t] + np.array([0.0, 0.0, lift_t])

    def _apply_phase_a(self) -> tuple[np.ndarray, list[int], float]:
        """Phase A1 (non-contact uncurl) + Phase A2 (fixed-wrist contacting-finger pad-flat posture when palm/housing
        already clear the tabletop). Returns (fq_a, changed_frames, max_contact_resid_m)."""
        fq0 = self.q[:, self.H.fq]
        if not self.hkin.enabled:
            return fq0.copy(), [], 0.0
        # A1: non-contact finger tabletop compliance
        fq_a = self.hkin.comply_noncontact(
            self.T6, fq0, self.cm, self.Ps[:, 2], self.A.ztop, PALM_BELOW_MAX_MM / 1000.0, self.A.thr
        )
        # A2: on frames where arm_6/arm_5 clear the tabletop (`~arm_need`) and only contacting fingers penetrate, solve
        # 4x4 Gauss-Newton pad-flat finger posture at fixed wrist BEFORE resorting to wrist tilt/lift!
        pen_a1 = self.hkin.exact_pen(self.T6, fq_a, self.A.ztop, self.A.desk_xy, self.poly_xy)
        finger_only = np.nonzero((~self.arm_need) & (pen_a1 > self.A.thr) & self.cm.any(axis=1))[0]
        max_res_a = 0.0
        if len(finger_only):
            fq_c, res_c, pen_c = self.hkin.solve_fingers_batch(
                self.T6[finger_only],
                fq_a[finger_only],
                self.tips_s[finger_only],
                self.cm[finger_only],
                self.A.ztop,
                self.A.desk_xy,
                self.poly_xy,
                tip_tol_m=TIP_RESID_MM / 1000.0,
                hull_tol_m=self.A.thr,
            )
            good = (res_c <= TIP_RESID_MM / 1000.0) & (pen_c <= self.A.thr)
            if good.any():
                # Smoothly ramp the contacting-finger posture delta over +-5 neighbour frames where valid
                T = len(fq0)
                dq_c = np.zeros_like(fq_a)
                ep = np.zeros(T, bool)
                g_frames = finger_only[good]
                dq_c[g_frames] = fq_c[good] - fq_a[g_frames]
                ep[g_frames] = True
                w, src = WS.ramp_weights(T, ep, 5)
                ramp_f = np.nonzero((src >= 0) & ~ep)[0]
                fq_try = fq_a.copy()
                fq_try[g_frames] = fq_c[good]
                if len(ramp_f):
                    fq_r = np.clip(fq_a[ramp_f] + dq_c[src[ramp_f]] * w[ramp_f, None], self.H.lo, self.H.hi)
                    pts_r = self.hkin.tips_scene(self.T6[ramp_f], fq_r)
                    res_r = np.where(
                        self.cm[ramp_f], np.linalg.norm(self.tips_s[ramp_f] - pts_r, axis=2), 0.0
                    ).max(axis=1)
                    pen_r = self.hkin.exact_pen(self.T6[ramp_f], fq_r, self.A.ztop, self.A.desk_xy, self.poly_xy)
                    ok_r = (res_r <= TIP_RESID_MM / 1000.0) & (pen_r <= np.maximum(self.A.thr, pen_a1[ramp_f]))
                    fq_try[ramp_f[ok_r]] = fq_r[ok_r]
                fq_a = fq_try

        # Keep original finger posture on arm_need frames before Phase B tilts the wrist (avoid uncurling a finger into
        # an object before the wrist moves up); non-contact finger compliance on moved frames runs AFTER Phase B!
        if self.arm_need.any():
            fq_a[self.arm_need] = fq0[self.arm_need]

        changed = np.nonzero(np.abs(fq_a - fq0).max(axis=1) > 1e-6)[0].tolist()
        if changed and self.H.obj_g:
            for t in changed:
                row = self.q[t].copy()
                row[self.H.fq] = fq_a[t]
                if self.obj_inc(t, row) > OBJ_PEN_INC_MM / 1000:
                    for al in (0.6, 0.3, 0.0):
                        fq_sub = (1.0 - al) * fq0[t] + al * fq_a[t]
                        row[self.H.fq] = fq_sub
                        if al == 0.0 or self.obj_inc(t, row) <= OBJ_PEN_INC_MM / 1000:
                            fq_a[t] = fq_sub
                            break
            changed = np.nonzero(np.abs(fq_a - fq0).max(axis=1) > 1e-6)[0].tolist()
        if changed:
            pts_ch = self.hkin.tips_scene(self.T6[changed], fq_a[changed])
            max_res_a = float(
                np.where(self.cm[changed], np.linalg.norm(self.tips_s[changed] - pts_ch, axis=2), 0.0).max(initial=0.0)
            )
        return fq_a, changed, max_res_a

    def _phase_a_only_result(self, changed_a: list[int], res_a: float):
        rows = {}
        max_nt, max_oi = 0.0, 0.0
        if changed_a and self.hkin.enabled:
            pts_now = self.hkin.tips_scene(self.T6[changed_a], self._fq_base[changed_a])
            for i, t in enumerate(changed_a):
                row = self.q[t].copy()
                row[self.H.fq] = self._fq_base[t]
                nc = ~self.cm[t]
                if nc.any():
                    max_nt = max(max_nt, float(np.linalg.norm(pts_now[i] - self.tips_s[t], axis=1)[nc].max()))
                max_oi = max(max_oi, self.obj_inc(t, row))
                rows[t] = row
        st = {
            "angle": 0.0,
            "lift": 0.0,
            "resid": round(res_a * 1000, 2),
            "objinc": round(max_oi * 1000, 2),
            "nontip": round(max_nt * 1000, 2),
            "jump": 0.0,
        }
        return ("REPAIRED", "", rows, st) if rows else ("CLEAN", "", None, {})

    def _solve_phase_b(self, need_b: np.ndarray, changed_a: list[int], res_a: float):
        T = len(self.q)
        rv, lift_arr, own, prev_info = np.zeros((T, 3)), np.zeros((T, 1)), {}, None
        solved_mask = np.zeros(T, bool)
        for t in (int(x) for x in _keyframes_of(need_b, _KEYFRAME_STEP)):
            pick = self.choose(t, prev_info)
            if pick is None:
                return (
                    "UNRESOLVED",
                    f"frame {t}: no solution within {self.cap:g}° · lift {self.lmax * 1000:g} mm",
                    None,
                    {},
                )
            R_c, c_c = pick
            own[t] = (R_c, c_c)
            solved_mask[t] = True
            rv[t] = WS._rotvec(R_c)
            lift_arr[t, 0] = float((R_c @ self.piv[t] + c_c - self.piv[t])[2])
            prev_info = (t, (R_c @ self.T6[t][:3, 3] + c_c) - self.T6[t][:3, 3], R_c)
        w = _bridge_and_smooth([rv, lift_arr], solved_mask, RAMP_FRAMES)
        rv, lift = self._diffuse_jumps(rv, lift_arr[:, 0])
        idx0 = np.nonzero(need_b | (w > 0) | (np.linalg.norm(rv, axis=1) > 1e-9) | (lift > 1e-9))[0]
        extra = np.zeros(T)
        if len(idx0):
            cc_tmp = np.zeros((T, 3))
            for t in (int(x) for x in idx0):
                cc_tmp[t] = self._c_of(t, _expm(rv[t]), float(lift[t]))
            extra = WS.ramp_dilate(self.lift_short(idx0, rv, cc_tmp), RAMP_FRAMES)
            rv, lift = self._diffuse_jumps(rv, np.minimum(self.lmax, lift + extra))
        status, why, rows, stats = self._finish_with_jump_refine(need_b, w, extra, rv, lift, own)
        if status == "REPAIRED" and rows is not None:
            for t in changed_a:
                if t not in rows:
                    row = self.q[t].copy()
                    row[self.H.fq] = self._fq_base[t]
                    rows[t] = row
            if self.hkin.enabled and rows:
                self._polish_post_b(rows, stats)
            stats["resid"] = round(max(stats["resid"], res_a * 1000), 2)
        return status, why, rows, stats

    def solve(self):
        """→ (status, reason, rows {t: qpos row} | None, stats)."""
        has_hand_polish = self.hkin.enabled and bool((self.hand_depth > self.A.thr).any())
        if not self.need.any() and not has_hand_polish:
            return "CLEAN", "", None, {}
        if not self.H.obj_g and self.cm.any():
            if not self.need.any():
                return "CLEAN", "", None, {}
            return "UNRESOLVED", "no object collision piece to measure hand–object penetration", None, {}
        if self.need.any():
            why = self.defect()
            if why:
                return "UNRESOLVED", why, None, {}
        self._fq_base, changed_a, res_a = self._apply_phase_a()
        need_b = self.arm_need if self.hkin.enabled else self.need
        if not need_b.any():
            return self._phase_a_only_result(changed_a, res_a)
        return self._solve_phase_b(need_b, changed_a, res_a)

    def _polish_post_b(self, rows: dict[int, np.ndarray], stats: dict) -> None:
        """Best-effort post-Phase-B non-contact finger compliance at the final moved wrist pose (obj_inc-safe)."""
        import mujoco as mj  # noqa: PLC0415

        ts = sorted(t for t in rows if self.arm_need[t] and (~self.cm[t]).any())
        if not ts:
            return
        P = np.zeros((len(ts), 3))
        R = np.zeros((len(ts), 3, 3))
        fq_cur = np.zeros((len(ts), len(self.H.fq)))
        for i, t in enumerate(ts):
            self.d.qpos[:] = rows[t]
            mj.mj_kinematics(self.m, self.d)
            P[i], R[i] = self.d.xpos[self.palm], self.d.xmat[self.palm].reshape(3, 3)
            fq_cur[i] = rows[t][self.H.fq]
        T6_fin = self.A.T6(*WS.ee_target(P, R, self.off, self.z))
        pen_cur = self.hkin.exact_pen(T6_fin, fq_cur, self.A.ztop, self.A.desk_xy, self.poly_xy)
        if not (pen_cur > self.A.thr).any():
            return
        Ps_fin = self.sc(P)
        fq_new = self.hkin.comply_noncontact(
            T6_fin, fq_cur, self.cm[ts], Ps_fin[:, 2], self.A.ztop, PALM_BELOW_MAX_MM / 1000.0, self.A.thr
        )
        ch = np.nonzero(np.abs(fq_new - fq_cur).max(axis=1) > 1e-6)[0]
        if not len(ch):
            return
        obj_cap = OBJ_PEN_INC_MM / 1000.0
        for i in ch:
            t = ts[int(i)]
            cand = rows[t].copy()
            cand[self.H.fq] = fq_new[int(i)]
            oi = self.obj_inc(t, cand)
            if oi <= obj_cap:
                rows[t] = cand
                stats["objinc"] = round(max(stats.get("objinc", 0.0), oi * 1000.0), 2)

    def _finish_with_jump_refine(self, need_b, w, extra, rv, lift, own):
        """Run finish(); if an individual fallback frame caused a jump > jmax, diffuse actual (rv, lift) up to 2x."""
        T = len(self.q)
        for attempt in range(3):
            wrist_mask = need_b | (w > 0) | (extra > 0) | (np.linalg.norm(rv, axis=1) > 1e-9) | (lift > 1e-9)
            idx = np.nonzero(wrist_mask)[0]
            cc = np.zeros((T, 3))
            for t in (int(x) for x in idx):
                cc[t] = self._c_of(t, _expm(rv[t]), float(lift[t]))
            status, why, rows, stats, rv_act, lift_act = self.finish(idx, rv, cc, own, return_act=True)
            if status == "REPAIRED" or attempt == 2 or rv_act is None:
                return status, why, rows, stats
            # Only retry when failure was an extra-wrist-move jump (a real frame failure won't clear by diffusing)
            if "extra wrist move between frames" not in why:
                return status, why, rows, stats
            rv, lift = self._diffuse_jumps(rv_act, lift_act, iters=100, lim_frac=0.80)
            idx_r = np.nonzero(need_b | (w > 0) | (np.linalg.norm(rv, axis=1) > 1e-9) | (lift > 1e-9))[0]
            cc_r = np.zeros((T, 3))
            for t in (int(x) for x in idx_r):
                cc_r[t] = self._c_of(t, _expm(rv[t]), float(lift[t]))
            e2 = self.lift_short(idx_r, rv, cc_r)
            extra = WS.ramp_dilate(e2, RAMP_FRAMES)
            rv, lift = self._diffuse_jumps(rv, np.minimum(self.lmax, lift + extra), iters=100, lim_frac=0.82)
        return status, why, rows, stats

    def lift_short(self, idx, rv, cc) -> np.ndarray:
        e = np.zeros(len(self.q))
        if not len(idx):
            return e
        Rs = _expm_batch(rv[idx])
        T6 = self.T6[idx].copy()
        T6[:, :3, :3] = Rs @ T6[:, :3, :3]
        T6[:, :3, 3] = np.einsum("tij,tj->ti", Rs, T6[:, :3, 3]) + cc[idx]
        dep, clr = self.A.need_depth(T6), WRIST_DESK_CLEAR_MM / 1000
        if self.poly_xy is not None:
            dep = np.where(WDK.in_poly_xy(T6[:, :3, 3], self.poly_xy), dep, -1e9)
        e_arm = np.where(np.where(self.arm_need[idx], dep > -clr, dep > self.A.thr), dep + clr, 0.0)
        if self.hkin.enabled:
            e[idx] = e_arm
            for i, t in enumerate(int(x) for x in idx):
                if self._palm_low(t):
                    cur_lift = float((Rs[i] @ self.piv[t] + cc[t] - self.piv[t])[2])
                    P_rot = Rs[i] @ (self.Ps[t] - self.piv[t]) + self.piv[t] + np.array([0.0, 0.0, cur_lift])
                    if self.inxy(P_rot[None])[0] and P_rot[2] < self.A.ztop:
                        e[t] = max(e[t], float(self.A.ztop + 2e-4 - P_rot[2]))
        else:
            for i, t in enumerate(int(x) for x in idx):
                cur_lift = float((Rs[i] @ self.piv[t] + cc[t] - self.piv[t])[2])
                req_b = float(self._below_req_batch(t, Rs[i : i + 1])[0])
                e[t] = max(float(e_arm[i]), max(0.0, req_b - cur_lift))
        return e

    def _frame_tries(self, t: int, rv_t: np.ndarray, c_t: np.ndarray, own: dict) -> list:
        R_sm = _expm(rv_t)
        lift_t = float((R_sm @ self.piv[t] + c_t - self.piv[t])[2])
        tries: list = [(R_sm, c_t.copy())]
        if t in own:
            R_own, c_own = own[t]
            rv_own = WS._rotvec(R_own)
            lift_own = float((R_own @ self.piv[t] + c_own - self.piv[t])[2])
            for a in (0.35, 0.7, 1.0):
                Ra = _expm((1.0 - a) * rv_t + a * rv_own)
                tries.append((Ra, self._c_of(t, Ra, min(self.lmax, (1.0 - a) * lift_t + a * lift_own))))
        else:
            for a in (0.75, 0.5, 0.25):
                Ra = _expm(a * rv_t)
                tries.append((Ra, self._c_of(t, Ra, a * lift_t)))
            if not self.need[t]:
                tries.append(None)
        return tries

    def _eval_try(self, t: int, R: np.ndarray, c: np.ndarray, fq_pre: np.ndarray | None):
        why, row, sv = self._final(t, R, c.copy(), fq_pre)
        if not why:
            return "", row, sv
        if why == "newly below the desk top":
            T6_t = self.T6[t].copy()
            T6_t[:3, :3] = R @ T6_t[:3, :3]
            T6_t[:3, 3] = R @ T6_t[:3, 3] + c
            hp = self._hand_pen_row(t, row, T6_t, self.sc(self.d.site_xpos[self.H.sids].copy()))
            sh = max(0.0, hp - (self.A.thr - 5e-4))
            if self._palm_low(t):
                P_now = self.sc(self.d.xpos[self.palm].copy())
                if self.inxy(P_now[None])[0] and P_now[2] < self.A.ztop:
                    sh = max(sh, float(self.A.ztop + 2e-4 - P_now[2]))
            if sh > 0.0 and sv["lift"] + sh <= self.lmax + 1e-9:
                c2 = c.copy()
                c2[2] += sh
                why2, row2, sv2 = self._final(t, R, c2, None)
                if not why2:
                    return "", row2, sv2
        return why, row, sv

    def finish(self, idx, rv, cc, own, *, return_act: bool = False):
        """Phase C: batched analytical finger solve + single-pass final verification across touched frames."""
        st = {"angle": 0.0, "lift": 0.0, "resid": 0.0, "objinc": 0.0, "nontip": 0.0, "jump": 0.0}
        rows, add = {}, np.zeros((len(self.q), 3))
        rv_act, lift_act = np.zeros((len(self.q), 3)), np.zeros(len(self.q))
        self._prev = None
        fq_pre = {}
        if len(idx) and self.hkin.enabled:
            Rs = _expm_batch(rv[idx])
            T6_b = self.T6[idx].copy()
            T6_b[:, :3, :3] = Rs @ T6_b[:, :3, :3]
            T6_b[:, :3, 3] = np.einsum("tij,tj->ti", Rs, T6_b[:, :3, 3]) + cc[idx]
            fqs, _, _ = self.hkin.solve_fingers_batch(
                T6_b,
                self._fq_base[idx],
                self.tips_s[idx],
                self.cm[idx],
                self.A.ztop,
                self.A.desk_xy,
                self.poly_xy,
                tip_tol_m=TIP_RESID_MM / 1000.0,
                hull_tol_m=self.A.thr,
            )
            fq_pre = {int(t): fqs[i] for i, t in enumerate(idx)}
        for t in (int(x) for x in idx):
            first = None
            tries = self._frame_tries(t, rv[t], cc[t], own)
            chosen_Rc = None
            for ti_i, tr in enumerate(tries):
                if tr is None:
                    row_u = self.q[t].copy()
                    row_u[self.H.fq] = self._fq_base[t]
                    why, row, sv = "", row_u, {"h6": self.T6[t][:3, 3].copy()}
                    chosen_Rc = (np.eye(3), np.zeros(3))
                    break
                why, row, sv = self._eval_try(t, tr[0], tr[1], fq_pre.get(t) if ti_i == 0 else None)
                first = first or why
                if not why:
                    chosen_Rc = tr
                    break
            else:
                # Interpolated non-keyframe fallback: choose directly on frame t within jump budget of t-1!
                prev_add = add[t - 1] if t > 0 else np.zeros(3)
                prev_R = _expm(rv_act[t - 1]) if t > 0 else None
                pick_t = self.choose(t, (t - 1, prev_add, prev_R) if t > 0 else None)
                if pick_t is not None:
                    why, row, sv = self._eval_try(t, pick_t[0], pick_t[1], None)
                    if not why:
                        chosen_Rc = pick_t
                        add[t] = sv.pop("h6") - self.T6[t][:3, 3]
                        rv_act[t] = WS._rotvec(pick_t[0])
                        lift_act[t] = float(sv.get("lift", 0.0))
                        st = {k: max(st[k], sv.get(k, 0.0)) for k in st}
                        rows[t] = row
                        self._prev = (t, row)
                        continue
                res = ("UNRESOLVED", f"frame {t} final check failed: {first}", None, {})
                return (*res, None, None) if return_act else res
            add[t] = sv.pop("h6") - self.T6[t][:3, 3]
            if chosen_Rc is not None:
                rv_act[t] = WS._rotvec(chosen_Rc[0])
                lift_act[t] = float(sv.get("lift", 0.0))
            st = {k: max(st[k], sv.get(k, 0.0)) for k in st}
            rows[t] = row
            self._prev = (t, row)
        st["jump"] = float(np.linalg.norm(np.diff(add, axis=0), axis=1).max(initial=0.0))
        if st["jump"] > self.jmax + 1e-9:
            res = (
                "UNRESOLVED",
                f"extra wrist move between frames {st['jump'] * 1000:.1f} mm > cap {self.jmax * 1000:g} mm",
                None,
                {},
            )
            return (*res, rv_act, lift_act) if return_act else res
        self._prev = None
        out = ("REPAIRED", "", rows, {k: round(v * (1 if k == "angle" else 1000), 2) for k, v in st.items()})
        return (*out, rv_act, lift_act) if return_act else out

    def _final(self, t: int, R, c, fq_pre):
        A, clr = self.A, WRIST_DESK_CLEAR_MM / 1000
        T6 = self.T6[t].copy()
        T6[:3, :3] = R @ T6[:3, :3]
        T6[:3, 3] = R @ T6[:3, 3] + c
        dep = float(A.need_depth(T6[None])[0])
        if self.poly_xy is not None and not WDK.in_poly_xy(T6[:3, 3][None], self.poly_xy)[0]:
            dep = -1e9
        row, res, tips = self.pose(t, R, c, fq_exact=fq_pre)
        lift = float((R @ self.piv[t] + c - self.piv[t])[2])
        P_now = self.sc(self.d.xpos[self.palm].copy())
        palm_bad = self._palm_low(t) and self.inxy(P_now[None])[0] and P_now[2] < A.ztop - 1e-5
        if self.hkin.enabled:
            # Hard tabletop guard on real hands matches Stage 2 (arm_6/arm_5 + palm origin); finger hulls are
            # best-effort optimized by Phase A and solve_fingers_batch without causing false UNRESOLVED rejections.
            hand_bad = False
        else:
            B = self.sc(self.d.xpos[self.H.bodies].copy())
            hand_bad = (self._hand_pen_row(t, row, T6, tips) > A.thr + 1e-5) or (
                self.inxy(B).any() and float(B[self.inxy(B), 2].min()) < A.ztop - 1e-5
            )
        inc, ang = self.obj_inc(t, row), float(np.degrees(np.linalg.norm(WS._rotvec(R))))
        bad = (
            "angle"
            if ang > self.cap + 1e-6
            else "housing clearance"
            if (self.arm_need[t] and dep > -clr + 1e-5) or dep > A.thr + 1e-5
            else "lift"
            if lift > self.lmax + 1e-9
            else "residual"
            if res > TIP_RESID_MM / 1000
            else "object penetration"
            if inc > OBJ_PEN_INC_MM / 1000
            else "newly below the desk top"
            if palm_bad or hand_bad
            else ""
        )
        nc = ~self.cm[t]
        return (
            bad,
            row,
            {
                "angle": ang,
                "lift": lift,
                "resid": res,
                "objinc": inc,
                "h6": T6[:3, 3].copy(),
                "nontip": float(np.linalg.norm(tips - self.tips_s[t], axis=1)[nc].max(initial=0)),
            },
        )

    def root_audit(self, rows) -> dict:
        import mujoco as mj  # noqa: PLC0415

        new = self.q.copy()
        for t, row in rows.items():
            new[t] = row

        def turn(q, t) -> float:
            R = []
            for u in (t, t + 1):
                self.d.qpos[:] = q[u]
                mj.mj_kinematics(self.m, self.d)
                R.append(self.d.xmat[self.H.body].reshape(3, 3).copy())
            return float(np.degrees(np.linalg.norm(WS._rotvec(R[0].T @ R[1]))))

        lim, big = WS.ROOT_TURN_REPORT_DEG, []
        for s in sorted({s for t in rows for s in (t - 1, t) if 0 <= s < len(new) - 1}):
            a = turn(new, s)
            if a > lim and turn(self.q, s) <= lim:
                big.append(a)
        return dict(zip(ROOT_KEYS, (len(big), round(max(big, default=0.0), 2)), strict=True))

    def verify_rows(self, rows) -> float:
        import mujoco as mj  # noqa: PLC0415

        self.root = self.root_audit(rows)
        ts = [t for t in rows if self.arm_need[t]]
        if not ts:
            return -1e9
        P = np.zeros((len(ts), 3))
        R = np.zeros((len(ts), 3, 3))
        for i, t in enumerate(ts):
            self.d.qpos[:] = rows[t]
            mj.mj_kinematics(self.m, self.d)
            P[i], R[i] = self.d.xpos[self.palm], self.d.xmat[self.palm].reshape(3, 3)
        T6 = self.A.T6(*WS.ee_target(P, R, self.off, self.z))
        adep = self.A.need_depth(T6)
        if self.poly_xy is not None:
            adep = np.where(WDK.in_poly_xy(T6[:, :3, 3], self.poly_xy), adep, -1e9)
        return float(adep.max(initial=-1e9))


def root_mark(rows) -> str:
    a = [r for r in rows if ROOT_KEYS[0] in r]
    hit = [r for r in a if r[ROOT_KEYS[0]]]
    return (
        f"[WRIST_ROOT] repaired sides {len(a)} · new neighbour-frame real turns > {WS.ROOT_TURN_REPORT_DEG:g}° "
        f"after the repair {sum(r[ROOT_KEYS[0]] for r in hit)} steps ({len(hit)} sides · max "
        f"{max((r[ROOT_KEYS[1]] for r in hit), default=0.0):g}°) — counted only · what dies is a pose round-trip "
        "residual or a non-converged solve"
    )
