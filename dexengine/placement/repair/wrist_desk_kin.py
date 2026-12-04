"""Vectorized whole-hand + fingertip kinematics and capture-table geometry for stage 2e (wrist_desk.py).

Unifies the tabletop clearance model across arm_6/arm_5 AND all 21 hand visual hulls (palm + 20 finger phalanges from
collision.hand_surface.hand_tree) without sequential MuJoCo retry loops:
  1. capture_desk_of  — maps the clip's actual capture tabletop into scene XY (GRAB desk_footprint_raw polygon when
                        present; pivot-centered desk box when a CENTER_SCENE dataset's capture origin sits outside the
                        canonical desk box; canonical desk box otherwise).
  2. HandHullKin      — cached 64-vertex hull geometry (palm + 20 finger groups), machine-exact analytical fingertip FK
                        (2e-16 m parity with MuJoCo site_xpos), Phase-A non-contact finger compliance, Phase-A2
                        fixed-wrist contacting-finger pad-flat posture compliance (4x4 Gauss-Newton with direct hull-z
                        barrier within TIP_RESID_MM), batched candidate evaluation, and FastRoot closed-form 6-DoF root.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dexengine.placement.repair import wrist_shift as WS

_KIN_CACHE: dict = {}
_SERVER_KEEP = ("_KIN_CACHE",)


def capture_desk_of(tree) -> tuple[tuple[tuple[float, float], tuple[float, float]], float, np.ndarray | None]:
    """Capture-frame tabletop geometry in scene coordinates → (desk_xy ((x0, x1), (y0, y1)), z_off, poly_xy | None)."""
    from dexengine.placement import search_policy as SP  # noqa: PLC0415
    from dexengine.placement.coords import core as VC  # noqa: PLC0415

    box = VC.desk_bounds_scene_for(tree, margin=0.0)
    z_off = VC.scene_z_offset(tree)
    if tree is None:
        return box, z_off, None
    tp = Path(tree) / "task_info.json"
    if not tp.is_file():
        return box, z_off, None
    ti = json.loads(tp.read_text())
    fp_raw = (ti.get("support") or {}).get("desk_footprint_raw")
    rz2 = WS.RZ_NEG90[:2, :2]
    if fp_raw and len(fp_raw) >= 3:
        pts = np.asarray(fp_raw, float)[:, :2] @ rz2.T
        if len(pts) >= 3:
            from scipy.spatial import ConvexHull  # noqa: PLC0415

            pts = pts[ConvexHull(pts).vertices]
        lo, hi = pts.min(0), pts.max(0)
        return ((float(lo[0]), float(hi[0])), (float(lo[1]), float(hi[1]))), z_off, pts

    ds = VC.tree_dataset(tree, ti)
    if ds in SP.CENTER_SCENE:
        piv_s = _clip_pivot_scene(Path(tree), rz2)
        (x0, x1), (y0, y1) = box
        # Shift the canonical desk box onto the capture activity center ONLY when the capture origin sits outside the
        # canonical tabletop box (e.g. camera/SLAM-origin clips in H2O and HOT3D).
        if piv_s is not None and not (x0 + 0.05 <= piv_s[0] <= x1 - 0.05 and y0 + 0.05 <= piv_s[1] <= y1 - 0.05):
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            dx, dy = float(piv_s[0] - cx), float(piv_s[1] - cy)
            return ((x0 + dx, x1 + dx), (y0 + dy, y1 + dy)), z_off, None
    return box, z_off, None


def _clip_pivot_scene(tree: Path, rz2: np.ndarray) -> np.ndarray | None:
    bp_p = tree / "0/body_positions.npz"
    if bp_p.is_file():
        with np.load(bp_p) as bp:
            arrs = [
                np.asarray(bp[k], float)[:, 0, :2]
                for k in ("right_hand_body_pos", "left_hand_body_pos")
                if k in bp.files and np.asarray(bp[k]).ndim == 3 and np.asarray(bp[k]).shape[1] > 0
            ]
            if not arrs:
                arrs = [
                    np.asarray(bp[k], float)[:, :2]
                    for k in ("right_wrists", "left_wrists", "right_palm", "left_palm")
                    if k in bp.files
                ]
            if not arrs:
                arrs = [np.asarray(bp[k], float)[:, :2] for k in bp.files if k.endswith(("_palm", "_wrist"))]
            if arrs:
                return np.concatenate(arrs, axis=0).mean(0) @ rz2.T
    kin_p = WS.original(tree / "0/trajectory_kinematic.npz", WS.WRIST_DESK_TAG)
    if kin_p.is_file():
        from dexengine.core import qpos_layout as QL  # noqa: PLC0415

        with np.load(kin_p) as z:
            q = np.asarray(z["qpos"], float)
        lay = QL.read(str(tree), nq=q.shape[1])
        arrs = [q[:, c : c + 2] for c in lay.hands.values()]
        if arrs:
            return np.concatenate(arrs, axis=0).mean(0) @ rz2.T
    return None


def in_poly_xy(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """(..., 2+) points inside a 2D convex polygon `poly` (M, 2) ordered CCW (ConvexHull.vertices)."""
    x, y = pts[..., 0], pts[..., 1]
    e = np.roll(poly, -1, axis=0) - poly
    cross = e[:, 0] * (y[..., None] - poly[:, 1]) - e[:, 1] * (x[..., None] - poly[:, 0])
    return (cross >= -1e-7).all(axis=-1)


class FastRoot:
    """Closed-form solver for the 6-DoF virtual wrist (3 slides + 3 principal hinges on a world child body), with exact
    MuJoCo read-back verification and fallback to WS.move_root when non-standard."""

    def __init__(self, m, body: int, rq: np.ndarray, rd: np.ndarray):
        import mujoco as mj  # noqa: PLC0415

        self.m, self.body, self.rq, self.rd = m, int(body), np.asarray(rq, int), np.asarray(rd, int)
        self.analytic = False
        if int(m.body_parentid[body]) != 0 or int(m.body_jntnum[body]) != 6:
            return
        ja = int(m.body_jntadr[body])
        if any(int(m.jnt_qposadr[ja + k]) != int(rq[k]) for k in range(6)):
            return
        types = [int(m.jnt_type[ja + k]) for k in range(6)]
        if types[:3] != [int(mj.mjtJoint.mjJNT_SLIDE)] * 3 or types[3:] != [int(mj.mjtJoint.mjJNT_HINGE)] * 3:
            return
        if np.abs(m.jnt_pos[ja : ja + 6]).max() > 1e-9:
            return
        self.p0 = np.asarray(m.body_pos[body], float)
        q0 = np.asarray(m.body_quat[body], float)
        self.R0 = Rotation.from_quat(q0[[1, 2, 3, 0]]).as_matrix()
        self.A_inv = np.linalg.inv(np.stack([np.asarray(m.jnt_axis[ja + k], float) for k in range(3)], axis=1))
        seq, sgn = "", []
        for k in range(3, 6):
            ax = np.asarray(m.jnt_axis[ja + k], float)
            i = int(np.abs(ax).argmax())
            if not np.allclose(np.abs(ax), np.eye(3)[i], atol=1e-9):
                return
            seq += "XYZ"[i]
            sgn.append(float(np.sign(ax[i])))
        self.seq = seq
        self.sgn = np.asarray(sgn, float)
        self.analytic = True

    def move(self, d, qpos_row: np.ndarray, Rm: np.ndarray, cm_: np.ndarray, ref=None) -> np.ndarray:
        import mujoco as mj  # noqa: PLC0415

        if not self.analytic:
            return WS.move_root(self.m, d, qpos_row, self.body, self.rq, self.rd, Rm, cm_, ref=ref)
        d.qpos[:] = qpos_row
        mj.mj_kinematics(self.m, d)
        pt = Rm @ d.xpos[self.body] + np.asarray(cm_, float)
        Rt = Rm @ d.xmat[self.body].reshape(3, 3)
        q_slide = self.A_inv @ (self.R0.T @ (pt - self.p0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ang = Rotation.from_matrix(self.R0.T @ Rt).as_euler(self.seq)
        q_hinge = np.asarray(ang, float) / self.sgn
        row_r = np.asarray(qpos_row, float)[self.rq]
        ref_h = row_r[3:] if ref is None else np.asarray(ref, float)[3:]
        q_hinge = q_hinge + 2.0 * np.pi * np.round((ref_h - q_hinge) / (2.0 * np.pi))
        q_hinge = q_hinge + 2.0 * np.pi * np.round((row_r[3:] - q_hinge) / (2.0 * np.pi))
        out = np.array(qpos_row, float)
        out[self.rq[:3]] = q_slide
        out[self.rq[3:]] = q_hinge
        d.qpos[:] = out
        mj.mj_kinematics(self.m, d)
        dp = float(np.linalg.norm(pt - d.xpos[self.body]))
        dr = float(np.linalg.norm(WS._rotvec(Rt @ d.xmat[self.body].reshape(3, 3).T)))
        if max(dp, dr) <= WS.ROOT_TOL_M:
            return d.qpos.copy()
        return WS.move_root(self.m, d, qpos_row, self.body, self.rq, self.rd, Rm, cm_, ref=ref)


def _load_hand_hull_data(urdf: str, arm: str, hand: str, side: str) -> dict:
    key = (str(urdf), arm, hand, side)
    if key in _KIN_CACHE:
        return _KIN_CACHE[key]
    from dexengine.placement.collision import arm_surface as AS  # noqa: PLC0415
    from dexengine.placement.collision import hand_surface as HSF  # noqa: PLC0415
    from dexengine.placement.collision import sim_collider as SC  # noqa: PLC0415

    last = SC.arm_link_names(arm, side)[-1]
    names = HSF.finger_names(hand, side)
    ht = HSF.hand_tree(urdf, last, names)
    shape_gids = [gi for gi, gr in enumerate(ht["groups"]) if gr["verts"] is not None]
    v_pad, hrecs = [], []
    for gi in shape_gids:
        v = np.asarray(ht["groups"][gi]["verts"], float)
        hrecs.append(AS.hull_record(ht["groups"][gi]["root"], gi, v))
        if len(v) < 64:
            v = np.vstack([v, np.repeat(v[:1], 64 - len(v), axis=0)])
        v_pad.append(v[:64])
    V_all = np.stack(v_pad, axis=0)  # (S_g, 64, 3)
    anc_cols: dict[int, list[int]] = {0: []}
    for jj in ht["joints"]:
        anc_cols[jj["g"]] = anc_cols[jj["pg"]] + [int(jj["col"])]
    res = {
        "ht": ht,
        "names": names,
        "shape_gids": np.asarray(shape_gids, int),
        "V_all": V_all,
        "hrecs": hrecs,
        "anc_cols": anc_cols,
        "rest": HSF.rest_finger_q(hand),
        "bud": HSF.finger_budget(hand),
    }
    _KIN_CACHE[key] = res
    return res


class HandHullKin:
    """Whole-hand (palm + 20 finger hulls) kinematics, exact prism penetration, Phase-A compliance & batched re-IK."""

    def __init__(
        self, arm_obj, hand_obj, side: str, T6_0: np.ndarray, fq_0: np.ndarray, tips_s0: np.ndarray, fmap: np.ndarray
    ):
        ctx = getattr(arm_obj, "ctx", None)
        self.enabled = bool(ctx is not None and "urdf" in ctx and "combo" in ctx)
        if not self.enabled:
            return
        arm_id, hand_id, _ = ctx["combo"]
        hd = _load_hand_hull_data(ctx["urdf"], arm_id, hand_id, side)
        self.ht = hd["ht"]
        self.shape_gids = hd["shape_gids"]
        self.V_all = hd["V_all"]  # (S_g, 64, 3)
        self.hrecs = hd["hrecs"]
        self.anc_cols = hd["anc_cols"]
        self.rest = np.clip(hd["rest"], hand_obj.lo, hand_obj.hi)
        self.bud = hd["bud"]
        self.lo, self.hi = hand_obj.lo, hand_obj.hi
        self.n_tips = len(hand_obj.sids)
        self.n_fq = len(hand_obj.fq)
        self.f_joints, self.f_cols, self.f_shape_pos = [], [], []
        self.f_j_moves_s: list[np.ndarray] = []  # (len(cols), len(spos)) bool mask: joint cj moves shape si!
        self.tip_gid = np.zeros(self.n_tips, int)
        self.tip_local = np.zeros((self.n_tips, 3))
        Tf0 = self.frames(fq_0[None])[0]
        Tw0 = T6_0 @ Tf0
        for fi in range(self.n_tips):
            cols_set = set(np.nonzero(fmap[fi])[0].tolist())
            jlist = [jj for jj in self.ht["joints"] if jj["col"] in cols_set]
            self.f_joints.append(jlist)
            self.f_cols.append(np.array([jj["col"] for jj in jlist], int))
            spos = np.asarray(
                [si for si, gi in enumerate(self.shape_gids) if gi > 0 and set(self.anc_cols[int(gi)]) & cols_set], int
            )
            self.f_shape_pos.append(spos)
            moves = np.zeros((len(jlist), len(spos)), bool)
            for cj, jj in enumerate(jlist):
                for sk, si in enumerate(spos):
                    gi = int(self.shape_gids[si])
                    moves[cj, sk] = (jj["g"] == gi) or (jj["col"] in self.anc_cols[gi])
            self.f_j_moves_s.append(moves)
            g_dist = max((jj["g"] for jj in jlist), key=lambda g: len(self.anc_cols[g]))
            self.tip_gid[fi] = g_dist
            Rw, tw = Tw0[g_dist, :3, :3], Tw0[g_dist, :3, 3]
            self.tip_local[fi] = Rw.T @ (tips_s0[fi] - tw)

    def frames(self, fq: np.ndarray) -> np.ndarray:
        from dexengine.placement.collision import hand_surface as HSF  # noqa: PLC0415

        return HSF.finger_frames(self.ht, fq)

    def tips_scene(self, T6: np.ndarray, fq: np.ndarray) -> np.ndarray:
        """Exact fingertip site scene coordinates (P, n_tips, 3) — matches MuJoCo d.site_xpos to ~2e-16 m."""
        Tf = self.frames(fq)
        Tw = T6[:, None] @ Tf
        out = np.empty((len(T6), self.n_tips, 3))
        for fi in range(self.n_tips):
            gd = self.tip_gid[fi]
            out[:, fi] = np.einsum("pij,j->pi", Tw[:, gd, :3, :3], self.tip_local[fi]) + Tw[:, gd, :3, 3]
        return out

    def world_verts(self, T6: np.ndarray, fq: np.ndarray) -> np.ndarray:
        Tf = self.frames(fq)[:, self.shape_gids]
        Tw = T6[:, None] @ Tf
        return np.einsum("pgij,gvj->pgvi", Tw[:, :, :3, :3], self.V_all) + Tw[:, :, :3, 3][:, :, None, :]

    def exact_pen(
        self, T6: np.ndarray, fq: np.ndarray, ztop: float, desk_xy, poly_xy: np.ndarray | None = None
    ) -> np.ndarray:
        """Exact max penetration depth (m, positive = below ztop) across palm + all 20 finger hulls per pose (P,)."""
        from dexengine.placement.collision import arm_surface as AS  # noqa: PLC0415

        Tf = self.frames(fq)[:, self.shape_gids]
        Tw = T6[:, None] @ Tf
        V = np.einsum("pgij,gvj->pgvi", Tw[:, :, :3, :3], self.V_all) + Tw[:, :, :3, 3][:, :, None, :]
        (x0, x1), (y0, y1) = desk_xy
        if poly_xy is not None:
            inb = in_poly_xy(V, poly_xy)
            z = np.amin(np.where(inb, V[..., 2], 1e9), axis=(1, 2))
            return np.where(z < 1e8, ztop - z, -1e9)
        lo, hi = V.min(-2), V.max(-2)
        hit = (hi[..., 0] >= x0) & (lo[..., 0] <= x1) & (hi[..., 1] >= y0) & (lo[..., 1] <= y1)
        inside = (lo[..., 0] >= x0) & (hi[..., 0] <= x1) & (lo[..., 1] >= y0) & (hi[..., 1] <= y1)
        ub = np.where(hit, ztop - lo[..., 2], -1e9)
        out = np.where(inside | ~hit, ub, -1e9).max(axis=1)
        straddle = hit & ~inside & (ub > out[:, None])
        if straddle.any():
            for si, h in enumerate(self.hrecs):
                ps = np.nonzero(straddle[:, si])[0]
                if len(ps):
                    pen_ps = AS._hull_desk_pen(h, Tw[ps, si, :3, :3], Tw[ps, si, :3, 3], ztop, desk_xy)
                    out[ps] = np.maximum(out[ps], pen_ps)
        return out

    def _noncontact_grad_polish(self, fi: int, cols, spos, moves, T6_sl, q_sl, z_target: float) -> np.ndarray:
        q_sl = q_sl.copy()
        n_sl = len(T6_sl)
        for _ in range(8):
            Tw_s = T6_sl[:, None] @ self.frames(q_sl)
            Tw_sh = Tw_s[:, self.shape_gids[spos]]
            Vs = (
                np.einsum("psij,svj->psvi", Tw_sh[:, :, :3, :3], self.V_all[spos])
                + Tw_sh[:, :, :3, 3][:, :, None, :]
            )
            flat_z = Vs[..., 2].reshape(n_sl, -1)
            amin = np.argmin(flat_z, axis=1)
            z_cur = flat_z[np.arange(n_sl), amin]
            need_m = z_cur < z_target
            if not need_m.any():
                break
            p_low = Vs.reshape(n_sl, -1, 3)[np.arange(n_sl), amin]
            sk_low = amin // 64
            grad = np.zeros((n_sl, len(cols)))
            for cj, jj in enumerate(self.f_joints[fi]):
                act_j = need_m & moves[cj, sk_low]
                if not act_j.any():
                    continue
                Tg = Tw_s[act_j, jj["g"]]
                ax_w = Tg[:, :3, :3] @ jj["axis"]
                grad[act_j, cj] = ax_w[:, 2] if jj["prism"] else np.cross(ax_w, p_low[act_j] - Tg[:, :3, 3])[:, 2]
            gnorm = np.linalg.norm(grad, axis=1, keepdims=True)
            step = np.where(
                (gnorm > 1e-6) & need_m[:, None],
                grad
                / np.maximum(gnorm, 1e-6)
                * np.minimum(0.22, (z_target - z_cur)[:, None] / np.maximum(gnorm, 1e-3)),
                0.0,
            )
            q_sl[:, cols] = np.clip(q_sl[:, cols] + step, self.lo[cols], self.hi[cols])
        return q_sl

    def _comply_one_finger(self, fi: int, T6, fq, cm, valid_t, V0, alphas, ztop, thr_m, target_clear_m, ramp_w):
        spos, cols, moves = self.f_shape_pos[fi], self.f_cols[fi], self.f_j_moves_s[fi]
        if not len(spos) or not len(cols):
            return
        free = valid_t & ~cm[:, fi]
        if not free.any():
            return
        minz_f0 = V0[..., 2][:, spos, :].min(axis=(1, 2))
        z_target = ztop + target_clear_m
        low_t = np.nonzero(free & (minz_f0 < z_target))[0]
        if not len(low_t):
            return
        K = len(low_t)
        q_base = fq[low_t]
        q_target = q_base[:, cols].copy()
        for cj in range(len(cols)):
            if "abd" not in self.ht["joints"][0].get("name", "") and self.lo[cols[cj]] >= -1e-4:
                q_target[:, cj] = self.rest[cols[cj]]
            else:
                q_target[:, cj] = 0.5 * q_base[:, cols[cj]] + 0.5 * self.rest[cols[cj]]
        q_grid = np.repeat(q_base[:, None, :], len(alphas), axis=1)
        q_grid[:, :, cols] = (
            (1.0 - alphas)[None, :, None] * q_base[:, None, cols] + alphas[None, :, None] * q_target[:, None, :]
        )
        Tf_g = self.frames(q_grid.reshape(-1, self.n_fq))[:, self.shape_gids[spos]].reshape(
            K, len(alphas), len(spos), 4, 4
        )
        Tw_g = T6[low_t, None, None] @ Tf_g
        Vz_g = (
            np.einsum("kasj,svj->kasv", Tw_g[:, :, :, 2, :3], self.V_all[spos]) + Tw_g[:, :, :, 2, 3][..., None]
        ).min(axis=(2, 3))
        clears = Vz_g >= z_target
        best_a = np.where(clears.any(axis=1), np.argmax(clears, axis=1), np.argmax(Vz_g, axis=1))
        q_pick = q_grid[np.arange(K), best_a]
        still_low = Vz_g[np.arange(K), best_a] < z_target
        if still_low.any():
            sl_idx = np.nonzero(still_low)[0]
            q_pick[sl_idx] = self._noncontact_grad_polish(
                fi, cols, spos, moves, T6[low_t[sl_idx]], q_pick[sl_idx], z_target
            )

        T = len(fq)
        dq = np.zeros((T, len(cols)))
        dq[low_t] = q_pick[:, cols] - fq[low_t][:, cols]
        ep = np.zeros(T, bool)
        ep[low_t] = np.linalg.norm(dq[low_t], axis=1) > 1e-5
        if not ep.any():
            return
        w, src = WS.ramp_weights(T, ep, ramp_w)
        dq_sm = np.zeros_like(dq)
        valid_src = (src >= 0) & ~cm[:, fi]
        dq_sm[valid_src] = dq[src[valid_src]] * w[valid_src, None]
        q_cand = fq.copy()
        q_cand[:, cols] = np.clip(fq[:, cols] + dq_sm, self.lo[cols], self.hi[cols])
        Tw_sm = T6[:, None] @ self.frames(q_cand)[:, self.shape_gids[spos]]
        Vz_sm = (
            np.einsum("psj,svj->psv", Tw_sm[:, :, 2, :3], self.V_all[spos]) + Tw_sm[:, :, 2, 3][..., None]
        ).min(axis=(1, 2))
        for idx_k, t_k in enumerate(low_t):
            if Vz_sm[t_k] < ztop - thr_m + 3e-4:
                q_cand[t_k, cols] = q_pick[idx_k, cols]
        worse = np.nonzero((~cm[:, fi]) & (Vz_sm < minz_f0 - 1e-4))[0]
        if len(worse):
            q_cand[worse[:, None], cols[None, :]] = fq[worse[:, None], cols[None, :]]
        fq[:, cols] = q_cand[:, cols]

    def comply_noncontact(
        self,
        T6: np.ndarray,
        fq0: np.ndarray,
        cm: np.ndarray,
        palm_z: np.ndarray,
        ztop: float,
        palm_below_max_m: float,
        thr_m: float,
        target_clear_m: float = 0.0012,
        ramp_w: int = 6,
    ) -> np.ndarray:
        """Phase A1: uncurl/adjust non-contact fingers whose hulls dip below ztop + target_clear_m, verifying monotonic
        z improvement after temporal smoothing so an arc mid-way never dips deeper than original."""
        fq = fq0.copy()
        valid_t = palm_z >= (ztop - palm_below_max_m)
        if not valid_t.any():
            return fq
        V0 = self.world_verts(T6, fq)
        alphas = np.linspace(0.0, 1.0, 17)
        for fi in range(self.n_tips):
            self._comply_one_finger(fi, T6, fq, cm, valid_t, V0, alphas, ztop, thr_m, target_clear_m, ramp_w)
        return fq

    def _init_dual_seeds(self, fq: np.ndarray, cm: np.ndarray):
        P = len(fq)
        active_fingers = []
        fq_2 = np.concatenate([fq, fq], axis=0)  # (2*P, n_fq)
        for fi in range(self.n_tips):
            act = np.nonzero(cm[:, fi])[0]
            if not len(act):
                continue
            cols = self.f_cols[fi]
            if len(cols) >= 4:
                q0_f = fq[act[:, None], cols[None, :]]
                fq_2[P + act, cols[0]] = np.clip(q0_f[:, 0] * 0.45, self.lo[cols[0]], self.hi[cols[0]])
                fq_2[P + act, cols[2]] = np.clip(q0_f[:, 2] + 0.65, self.lo[cols[2]], self.hi[cols[2]])
                fq_2[P + act, cols[3]] = np.clip(q0_f[:, 3] * 0.25, self.lo[cols[3]], self.hi[cols[3]])
            act2 = np.concatenate([act, P + act])
            active_fingers.append(
                (fi, act, act2, cols, self.f_shape_pos[fi], self.f_j_moves_s[fi], self.tip_gid[fi])
            )
        return fq_2, active_fingers

    def _hull_barrier_row(self, fi: int, spos, moves, Tw_f1, z_goal: float, Pa: int, kc: int):
        J_row = np.zeros((Pa, kc))
        e_z1 = np.zeros(Pa)
        if not len(spos):
            return J_row, e_z1
        Tw_sh = Tw_f1[:, self.shape_gids[spos]]
        flat_z = (
            np.einsum("psj,svj->psv", Tw_sh[:, :, 2, :3], self.V_all[spos]) + Tw_sh[:, :, 2, 3][..., None]
        ).reshape(Pa, -1)
        amin = np.argmin(flat_z, axis=1)
        viol = z_goal - flat_z[np.arange(Pa), amin]
        active_b = viol > 0.0
        if not active_b.any():
            return J_row, e_z1
        w_b = 3.5
        e_z1[active_b] = w_b * viol[active_b]
        ab_idx = np.nonzero(active_b)[0]
        sk_ab, vk_ab = amin[ab_idx] // 64, amin[ab_idx] % 64
        T_ab = Tw_sh[ab_idx, sk_ab]
        p_low = np.zeros((Pa, 3))
        p_low[ab_idx] = np.einsum("nij,nj->ni", T_ab[:, :3, :3], self.V_all[spos[sk_ab], vk_ab]) + T_ab[:, :3, 3]
        sk_low = amin // 64
        for cj, jj in enumerate(self.f_joints[fi]):
            mj_mask = active_b & moves[cj, sk_low]
            if mj_mask.any():
                Tg = Tw_f1[mj_mask, jj["g"]]
                ax_w = Tg[:, :3, :3] @ jj["axis"]
                gz = ax_w[:, 2] if jj["prism"] else np.cross(ax_w, p_low[mj_mask] - Tg[:, :3, 3])[:, 2]
                J_row[mj_mask, cj] = w_b * gz
        return J_row, e_z1

    def _finger_dual_step(self, Tw, tips_target_s, entry, z_goal, dead_r, lam, eye3, eye4, fq_2):
        fi, act, act2, cols, spos, moves, gd = entry
        Pa, kc = len(act), len(cols)
        Tw_f = Tw[act2]
        tgt_f = tips_target_s[act, fi]
        tgt_2 = np.concatenate([tgt_f, tgt_f], axis=0)
        p_tip = np.einsum("pij,j->pi", Tw_f[:, gd, :3, :3], self.tip_local[fi]) + Tw_f[:, gd, :3, 3]
        diff = tgt_2 - p_tip

        J3 = np.zeros((2 * Pa, 3, kc))
        for cj, jj in enumerate(self.f_joints[fi]):
            Tg = Tw_f[:, jj["g"]]
            ax_w = Tg[:, :3, :3] @ jj["axis"]
            J3[:, :, cj] = ax_w if jj["prism"] else np.cross(ax_w, p_tip - Tg[:, :3, 3])

        J0 = J3[:Pa]
        JJt0 = np.einsum("pij,pkj->pik", J0, J0) + lam * eye3
        dq0 = np.clip(np.einsum("pji,pj->pi", J0, np.linalg.solve(JJt0, diff[:Pa, :, None])[..., 0]), -0.45, 0.45)

        diff1 = diff[Pa:]
        dist1 = np.linalg.norm(diff1, axis=1, keepdims=True)
        e_tip1 = np.where(dist1 > dead_r, diff1 * ((dist1 - 0.5 * dead_r) / np.maximum(dist1, 1e-9)), 0.20 * diff1)
        J1 = np.zeros((Pa, 4, kc))
        J1[:, :3, :] = J3[Pa:]
        J1[:, 3, :], e_z1 = self._hull_barrier_row(fi, spos, moves, Tw_f[Pa:], z_goal, Pa, kc)
        rhs1 = np.concatenate([e_tip1, e_z1[:, None]], axis=1)
        JJt1 = np.einsum("pij,pkj->pik", J1, J1) + (4.0 * lam) * eye4
        dq1 = np.clip(np.einsum("pji,pj->pi", J1, np.linalg.solve(JJt1, rhs1[..., None])[..., 0]), -0.35, 0.35)

        dq = np.concatenate([dq0, dq1], axis=0)
        fq_2[act2[:, None], cols[None, :]] = np.clip(
            fq_2[act2[:, None], cols[None, :]] + dq, self.lo[cols], self.hi[cols]
        )

    def _select_dual_seed(self, Tw, tips_target_s, entry, ztop, tip_tol_m, hull_tol_m, fq, fq_2):
        fi, act, act2, cols, spos, _moves, gd = entry
        Pa, kc = len(act), len(cols)
        Tw_f = Tw[act2]
        tgt_2 = np.concatenate([tips_target_s[act, fi], tips_target_s[act, fi]], axis=0)
        p_tip = np.einsum("pij,j->pi", Tw_f[:, gd, :3, :3], self.tip_local[fi]) + Tw_f[:, gd, :3, 3]
        res_2 = np.linalg.norm(tgt_2 - p_tip, axis=1).reshape(2, Pa)
        if len(spos):
            Tw_sh = Tw_f[:, self.shape_gids[spos]]
            z_min_2 = (
                np.einsum("psj,svj->psv", Tw_sh[:, :, 2, :3], self.V_all[spos]) + Tw_sh[:, :, 2, 3][..., None]
            ).min(axis=(1, 2)).reshape(2, Pa)
            pen_2 = ztop - z_min_2
        else:
            pen_2 = np.full((2, Pa), -1e9)
        tip_ok = res_2 <= tip_tol_m - 5e-5
        both_ok = tip_ok & (pen_2 <= hull_tol_m - 1e-4)
        q0_f = fq[act[:, None], cols[None, :]]
        q_cand = fq_2[act2[:, None], cols[None, :]].reshape(2, Pa, kc)
        dist_q = np.linalg.norm(q_cand - q0_f[None], axis=2)
        cost_2 = np.where(
            both_ok,
            dist_q * 1e-3,
            np.where(tip_ok, 1.0 + np.maximum(0.0, pen_2) * 10.0 + dist_q * 1e-3, 100.0 + res_2 * 100.0),
        )
        fq[act[:, None], cols[None, :]] = q_cand[np.argmin(cost_2, axis=0), np.arange(Pa)]

    def solve_fingers_batch(
        self,
        T6: np.ndarray,
        fq_init: np.ndarray,
        tips_target_s: np.ndarray,
        cm: np.ndarray,
        ztop: float,
        desk_xy,
        poly_xy: np.ndarray | None = None,
        tip_tol_m: float = 0.005,
        hull_tol_m: float = 0.002,
        iters: int = 8,
        lam: float = 2e-4,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batched dual-seed fingertip + tabletop-hull-barrier solver across P poses.

        Vectorizes ALL 5 fingers inside one outer iteration loop (Seed 0: pure exact fingertip tracking; Seed 1: 4x4
        Gauss-Newton pad-flat + tabletop hull-z barrier). Returns (fq_solved, worst_tip_resid, exact_hand_pen).
        """
        fq = fq_init.copy()
        z_goal = ztop - hull_tol_m + 0.0006
        dead_r = max(0.0, tip_tol_m - 0.0008)
        if cm.any():
            fq_2, active_fingers = self._init_dual_seeds(fq, cm)
            T6_2 = np.concatenate([T6, T6], axis=0)
            eye3, eye4 = np.eye(3)[None], np.eye(4)[None]
            for _it in range(iters):
                Tw = T6_2[:, None] @ self.frames(fq_2)
                for entry in active_fingers:
                    self._finger_dual_step(Tw, tips_target_s, entry, z_goal, dead_r, lam, eye3, eye4, fq_2)
            Tw = T6_2[:, None] @ self.frames(fq_2)
            for entry in active_fingers:
                self._select_dual_seed(Tw, tips_target_s, entry, ztop, tip_tol_m, hull_tol_m, fq, fq_2)

        pts_final = self.tips_scene(T6, fq)
        resid = np.where(cm, np.linalg.norm(tips_target_s - pts_final, axis=2), 0.0).max(axis=1)
        pen = self.exact_pen(T6, fq, ztop, desk_xy, poly_xy)
        return fq, resid, pen
