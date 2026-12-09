"""Batched all-frame confirm (track_full_multi): targets, random starts, tracking, post checks, selection."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from dexengine.placement.collision import core as SCL
from dexengine.placement.collision import core_torch as SCT
from dexengine.placement.judge import clip_time as _CT  # [CLIP_T] per-clip stage seconds
from dexengine.placement.judge.common import _cand_place
from dexengine.placement.reach_map import batch_ik as OPG
from dexengine.placement.retime import stretch as VST

DEV, DT = OPG.DEV, OPG.DT


class TrackMixin:
    _ABL = frozenset()  # --track-ablate parts switched off (set at boot; empty = canonical)
    _TFM_STAT = None  # graft / ball counters, only while --track-ablate is given

    @_CT.timed("confirm")
    def track_full_multi(self, plc):
        """Confirm the FULL (track) of several placement candidates as **one
        GPU batch**.

        The only reason track is slow is the sequential per-frame GPU round trips (T2 of
        them), and the number of round trips is independent of batch size — stacking the seeds
        of B candidates into (B×M) rows advances B of them together in one round trip (same
        clip, so T2 is identical). The meaning of each item is the same as the FULL (track)
        branch of a single dp_confirm: same seed count, same reseed rule, same early abort,
        same scoring, same post-checks (error p99 → stretch → desk penetration). Only the
        randomness differs. The gate (sparse) is the
        barrier that keeps judge = bake consistent, so it is **not batched** — the caller puts
        only gate-passing candidates in here.

        plc: [dict(piv, yaw, dcap, dzm, gateq={side: (T2g,n)|None})]
        Returns: [(ok, met, q_both, err)] — q_both is {side: (T2,n)} on a pass, err is the
        per-side ep99 (for the branch-and-bound exclusion radius of a failing cell).

        Per side: _tfm_targets → _tfm_seeds → _tfm_track → _tfm_post_pen → _tfm_select; tk = the side's shared
        values (side · IK · length · budget · candidate indices · result lists).
        """
        a = self.a
        B = len(plc)
        r_ok = [True] * B
        r_met = [{} for _ in range(B)]
        r_q = [{} for _ in range(B)]
        r_err = [{} for _ in range(B)]
        act = list(range(B))
        _M = max(1, a.track_seeds)
        NS = max(a.random_start_mult * _M, a.random_start_min)  # random IK starts (paper: max(4 M, 32))
        DDl = np.deg2rad(12)
        for side, S in self.sides.items():
            if not act:
                break
            _ik = S["ik"]
            nj = _ik.n
            P0t, R0t = (self.FULL if self.FULL else {side: None})[side]
            T2 = len(P0t)
            budF = self.BUDGET[side]
            Ba = len(act)
            tk = SimpleNamespace(
                side=side,
                _ik=_ik,
                nj=nj,
                T2=T2,
                budF=budF,
                Ba=Ba,
                act=act,
                plc=plc,
                _M=_M,
                NS=NS,
                r_ok=r_ok,
                r_met=r_met,
                r_q=r_q,
                r_err=r_err,
            )
            Tt_all, qdp_all = self._tfm_targets(tk, S, P0t, R0t)
            tk.S = S
            tk.Tt_all = Tt_all  # read by the arm-flip rule and nullspace trajectory rescue in _tfm_select
            seeds = self._tfm_seeds(tk, Tt_all, qdp_all, DDl)
            E, QQ, alive = self._tfm_track(tk, Tt_all, qdp_all, seeds)
            _vs_pre, _pen_pre = self._tfm_post_pen(tk, E, QQ, alive)
            act = self._tfm_select(tk, QQ, alive, _vs_pre, _pen_pre)
        return [(r_ok[b] and len(r_q[b]) == len(self.sides), r_met[b], r_q[b], r_err[b]) for b in range(B)]

    def _tfm_targets(self, tk, S, P0t, R0t):
        """Per candidate: all-frame targets Tt_all and the gate-path seed qdp_all (interpolated to the confirm
        spacing)."""
        side, act, plc, T2, nj, Ba = tk.side, tk.act, tk.plc, tk.T2, tk.nj, tk.Ba
        Tt_all = torch.zeros((Ba, T2, 4, 4), dtype=DT, device=DEV)
        qdp_all = np.zeros((Ba, T2, nj), np.float64)
        for bi, b in enumerate(act):
            p = plc[b]
            Ry = Rotation.from_euler("z", p["yaw"], degrees=True)
            Pc = Ry.apply(P0t - p["piv"]) + p["piv"] + np.array([p["dcap"][0], p["dcap"][1], 0.0])
            Rc = Ry * R0t
            pb = self.rz.apply(Pc + Rc.apply(self.palm_off)) + np.array([0, 0, self.Z_OFF]) - S["base"]
            pb[:, 2] -= p["dzm"]
            Tt_all[bi, :, 3, 3] = 1
            Tt_all[bi, :, :3, :3] = torch.tensor((self.rz * Rc).as_matrix(), dtype=DT, device=DEV)
            Tt_all[bi, :, :3, 3] = torch.tensor(pb, dtype=DT, device=DEV)
            _gq = (p.get("gateq") or {}).get(side)
            if _gq is not None and len(_gq) > 1 and "coarse" not in self._ABL:
                # targets here are all frames (FULL), so gate entry i maps to frame i×GATE_STEP
                _ksg = np.arange(len(_gq)) * self.GATE_STEP
                for j in range(nj):
                    qdp_all[bi, :, j] = np.interp(np.arange(T2), _ksg, _gq[:, j])
        return Tt_all, qdp_all

    def _tfm_seeds(self, tk, Tt_all, qdp_all, DDl):
        """Seeds: solve (Ba x NS) random starts at the first frame and keep M per candidate after the 12° dedup."""
        _ik, nj, Ba, NS, _M = tk._ik, tk.nj, tk.Ba, tk.NS, tk._M
        # seed init: (Ba×NS) multistart → M per item via 12° dedup
        q0 = _ik.lo + torch.rand(Ba * NS, nj, dtype=DT, device=DEV, generator=self._JGEN) * _ik.rng_
        _nocoarse = "coarse" in self._ABL  # ablation: every start stays random, the coarse path seeds nothing
        if not _nocoarse:
            q0.view(Ba, NS, nj)[:, 0] = torch.tensor(qdp_all[:, 0], dtype=DT, device=DEV)
        T0 = Tt_all[:, 0].repeat_interleave(NS, 0)
        qs0, pe0, re0, _ = _ik._dls_fast(T0, 60, 1e-2, 0.0, q0, use_graph=False)
        ok0 = ((pe0 < 0.010) & (re0 < 8.0)).view(Ba, NS).cpu().numpy()
        qn0 = qs0.view(Ba, NS, nj).cpu().numpy()
        seeds = np.empty((Ba, _M, nj))
        for bi in range(Ba):
            sd = []
            for i0 in np.flatnonzero(ok0[bi]):
                qc = qn0[bi, i0]
                if not sd or min(np.abs(np.asarray(sd) - qc).max(1)) > DDl:
                    sd.append(qc)
                if len(sd) >= _M:
                    break
            if not sd:  # no start reached frame 0: the coarse-path pose — ablation: the closest random start
                sd = [qn0[bi, int(pe0.view(Ba, NS)[bi].argmin())]] if _nocoarse else [qdp_all[bi, 0]]
            while len(sd) < _M:
                sd.append(sd[len(sd) % len(sd)])
            seeds[bi] = np.stack(sd[:_M])
        return seeds

    def _tfm_track(self, tk, Tt_all, qdp_all, seeds):
        """Frame-sequential tracking (B candidates x M seeds per round trip): reseed, branch switch (ball samples),
        early abort. Returns (E per-seed error, QQ per-seed joints, alive candidates); dead candidates are written to
        tk.r_ok / tk.r_met."""
        a = self.a
        side, _ik, nj, T2, Ba, act, _M, NS = tk.side, tk._ik, tk.nj, tk.T2, tk.Ba, tk.act, tk._M, tk.NS
        r_ok, r_met = tk.r_ok, tk.r_met
        Q = torch.tensor(seeds, dtype=DT, device=DEV)  # (Ba,M,n)
        E_g = torch.zeros((Ba, _M, T2), dtype=torch.float32, device=DEV)
        QQ_g = torch.zeros((Ba, _M, T2, nj), dtype=torch.float32, device=DEV)
        hope_g = torch.zeros(Ba, dtype=torch.int32, device=DEV)
        hmax = max(3, int(0.01 * T2))
        rbud = np.full(Ba, int(a.track_reseeds))
        rbud_g = torch.full((Ba,), int(a.track_reseeds), dtype=torch.int32, device=DEV)
        alive_g = torch.ones(Ba, dtype=torch.bool, device=DEV)
        qdp_t = torch.tensor(qdp_all, dtype=DT, device=DEV)
        err_thr = float(a.dp_err_mm) / 1000.0
        for f_ in range(T2):
            idx = torch.nonzero(alive_g, as_tuple=True)[0]
            na = int(idx.numel())
            if not na:
                break
            Qp = Q[idx].clone() if (a.jump_max > 0 and f_ > 0) else None
            Tf = Tt_all[idx, f_]  # (Na,4,4)
            _dls_fn = getattr(_ik, "_dls_fast", _ik._dls)
            Qa, pe, _re, _ = _dls_fn(Tf.repeat_interleave(_M, 0), a.track_iters, 1e-2, 0.0, Q[idx].reshape(-1, nj))
            Qb = Qa.view(na, _M, nj)
            pe_v = pe.view(na, _M)
            bad = pe_v > 0.010
            need_g = bad.any(1) & (rbud_g[idx] > 0)
            if bool(need_g.any()):
                ai = idx.cpu().numpy()
                need = need_g.cpu().numpy()
                self._reseed_round(need, rbud, ai, Qb, bad, qdp_t, idx, f_, _M, _ik, Tf, nj, pe_v, Qp, a, NS)
                rbud_g[idx] = torch.tensor(rbud[ai], dtype=torch.int32, device=DEV)
            Q[idx] = Qb
            QQ_g[idx, :, f_] = Qb
            E_g[idx, :, f_] = pe_v
            worse = pe_v.amin(1) > err_thr
            hope_g[idx] = hope_g[idx] + worse.to(torch.int32)
            died_sub = hope_g[idx] > hmax
            alive_g[idx] = ~died_sub
        alive = alive_g.cpu().numpy()
        hope = hope_g.cpu().numpy()
        for k3 in np.flatnonzero(~alive):
            b = act[int(k3)]
            r_ok[b] = False
            r_met[b] = {side: f"early_stop(unreachable {int(hope[k3])} frames)"}
        return E_g.cpu().numpy(), QQ_g.cpu().numpy(), alive

    def _reseed_round(self, need, rbud, ai, Qb, bad, qdp_t, idx, f_, _M, _ik, Tf, nj, pe_v, Qp, a, NS):
        """Reseed the seeds that broke at this frame: re-solve from the coarse path (graft), then ball samples around
        the previous pose."""
        nb = np.flatnonzero(need)
        rbud[ai[nb]] -= 1
        sel = torch.tensor(nb, dtype=torch.long, device=DEV)
        if not (self._ABL & {"coarse", "graft"}):  # ablation: no re-solve from the coarse path
            Q2 = Qb[sel].clone()
            badb = bad[sel]
            prop = qdp_t[idx[sel], f_].unsqueeze(1).expand(-1, _M, -1)
            Q2 = torch.where(badb.unsqueeze(-1), prop, Q2)
            Q2f, pe2, _, _ = _ik._dls_fast(Tf[sel].repeat_interleave(_M, 0), 8, 1e-2, 0.0, Q2.reshape(-1, nj), use_graph=False)
            pe2v = pe2.view(len(nb), _M)
            imp = pe2v < pe_v[sel]
            if Qp is not None:  # a DP graft that breaks the branch must not be adopted
                imp = imp & ((Q2f.view(len(nb), _M, nj) - Qp[sel]).norm(dim=-1) <= a.jump_max)
            Qb[sel] = torch.where(imp.unsqueeze(-1), Q2f.view(len(nb), _M, nj), Qb[sel])
            pe_v[sel] = torch.where(imp, pe2v, pe_v[sel])
            if self._TFM_STAT is not None:
                self._TFM_STAT["graft_tried"] += len(nb)
                self._TFM_STAT["graft_taken"] += int(imp.any(1).sum())
        bad2 = pe_v[sel] > 0.010
        self._ball_rescue(bad2, Qp, sel, NS, _M, nj, a, _ik, Tf, Qb, pe_v)

    def _ball_rescue(self, bad2, Qp, sel, NS, _M, nj, a, _ik, Tf, Qb, pe_v):
        """Seeds still broken after the graft: multistart IK samples (inside the jump ball around the previous pose when
        set), the closest valid one per seed."""
        if bool(bad2.any()) and "ball" not in self._ABL:  # ablation: no ball-sample rescue
            if self._TFM_STAT is not None:
                self._TFM_STAT["ball_tried"] += int(bad2.any(1).sum())
            nb2 = torch.nonzero(bad2.any(1)).squeeze(-1)
            Ns2 = int(nb2.numel())
            if Qp is not None:
                # Ball sample around the previous solution instead of the whole
                # joint range — a discontinuous rescue is discarded by the jump guard anyway
                _ctr = Qp[sel][nb2].repeat_interleave((NS + _M - 1) // _M, 1)[:, :NS]
                q3 = (
                    _ctr
                    + (torch.rand(Ns2, NS, nj, dtype=DT, device=DEV, generator=self._JGEN) * 2 - 1) * (a.jump_max * 0.5)
                ).reshape(Ns2 * NS, nj)
                q3 = torch.max(torch.min(q3, _ik.lo + _ik.rng_), _ik.lo)
            else:
                q3 = _ik.lo + torch.rand(Ns2 * NS, nj, dtype=DT, device=DEV, generator=self._JGEN) * _ik.rng_
            q3, pe3, re3, _ = _ik._dls_fast(Tf[sel][nb2].repeat_interleave(NS, 0), 40, 1e-2, 0.0, q3, use_graph=False)
            v3 = ((pe3 < 0.010) & (re3 < 8.0)).view(Ns2, NS)
            q3v = q3.view(Ns2, NS, nj)
            pe3v = pe3.view(Ns2, NS)
            for k2 in range(Ns2):
                if not bool(v3[k2].any()):
                    continue
                bs2 = sel[nb2[k2]]
                _ref = Qb[bs2] if Qp is None else Qp[bs2]
                d3 = (q3v[k2][None, :, :] - _ref[:, None, :]).abs().amax(-1)
                if Qp is not None:  # solutions outside the ball are void
                    d3 = torch.where(
                        (q3v[k2][None, :, :] - _ref[:, None, :]).norm(dim=-1) <= a.jump_max,
                        d3,
                        torch.full_like(d3, 1e9),
                    )
                d3 = torch.where(v3[k2][None, :], d3, torch.full_like(d3, 1e9))
                pick = d3.argmin(1)
                take = (pe_v[bs2] > 0.010) & (pe3v[k2][pick] < pe_v[bs2])
                if Qp is not None:
                    take = take & (d3.gather(1, pick[:, None]).squeeze(1) < 1e8)
                Qb[bs2] = torch.where(take[:, None], q3v[k2][pick], Qb[bs2])
                pe_v[bs2] = torch.where(take, pe3v[k2][pick], pe_v[bs2])
                if self._TFM_STAT is not None:
                    self._TFM_STAT["ball_taken"] += int(bool(take.any()))

    def _tfm_post_pen(self, tk, E, QQ, alive):
        """Post-check penetration (FULL) of every surviving (candidate, tried seed) pair in one tensor call.
        Returns (_vs_pre, _pen_pre)."""
        a = self.a
        side, T2, budF, act, plc, _M = tk.side, tk.T2, tk.budF, tk.act, tk.plc, tk._M
        # The FULL post-check penetration (chords ×8, 13 samples, self merge) for every
        # (candidate, tried seed) pair in ONE tensor call. vs/order/tries are computed here once
        # per alive candidate and read below; a tried seed only reaches the penetration check when
        # vs ≤ dp_err_mm, so every pair the loop below asks for is in _pen_pre by construction.
        _vs_pre, _pen_pre = {}, {}
        for bi, _b in enumerate(act):
            if not alive[bi]:
                continue
            vs = np.array(
                [
                    (
                        VST.weighted_p99(
                            E[bi, m_].astype(np.float64) * 1000.0,
                            QQ[bi, m_].astype(np.float64),
                            budF,
                            a.dp_safety,
                            floor=self._ff(1, T2),
                        )
                        if T2 > 1
                        else float(np.percentile(E[bi, m_] * 1000.0, 99))
                    )
                    for m_ in range(_M)
                ]
            )
            order_m = np.argsort(vs)
            tries = [int(m_) for m_ in order_m if vs[m_] <= a.dp_err_mm] or [int(order_m[0])]
            _vs_pre[bi] = (vs, order_m, tries)
        _items = [(bi, m_) for bi in _vs_pre for m_ in _vs_pre[bi][2] if _vs_pre[bi][0][m_] <= a.dp_err_mm]
        if _items:
            _qb = torch.tensor(
                np.stack([QQ[bi, m_].astype(np.float64) for bi, m_ in _items]), dtype=torch.float64, device=DEV
            )
            _zb = torch.tensor([float(plc[act[bi]]["dzm"]) for bi, m_ in _items], dtype=torch.float64, device=DEV)
            _CHf = max(1, self.POST_CHECK_POSES // max(1, T2 * 8))
            _res = []
            for c0 in range(0, len(_items), _CHf):
                with SCL.AP.mesh_ruler():  # the decision — torch twin of DESK_CTX (the original mesh)
                    _res += SCT.desk_penetration_t(
                        self._TCD[side], _qb[c0 : c0 + _CHf], z_off=_zb[c0 : c0 + _CHf], desk_xy=self.DESK_XY
                    )
            _pen_pre = dict(zip(_items, _res))
        return _vs_pre, _pen_pre

    def _f0_seed_ok(self, f0g, side: str, q0, b: int, plc) -> tuple[bool, str]:
        """Frame-0 arm-object check for one candidate seed when the pre-bake guard is bound."""
        if f0g is None:
            return True, ""
        return f0g.side_arm_ok(side, q0, float(plc[b]["dzm"]), _cand_place(plc[b]))

    def _tfm_eval_seed(self, tk, bi: int, b: int, m_: int, qf2, ep99: float, _pen_pre, f0g):
        """Evaluate one tracked seed through error → stretch → jump → arm_flip → desk/torso → swivel → f0_pen."""
        a, side, budF, plc = self.a, tk.side, tk.budF, tk.plc
        if ep99 > a.dp_err_mm:
            return None, f"error_p99={ep99:.0f}mm"
        stretch = VST.total_stretch(qf2, budF, a.dp_safety, floor=self._ff(1, len(qf2)))
        if stretch > a.dp_max_stretch:
            return None, f"stretch_x{stretch:.1f}(max_speed_ratio{VST.raw_ratio_max(qf2, budF):.0f})"
        jm_ = float(np.linalg.norm(np.diff(qf2, axis=0), axis=1).max()) if len(qf2) > 1 else 0.0
        if a.jump_max > 0 and jm_ > a.jump_max:
            return None, f"jump{jm_:.1f}rad"
        _afp = None
        if a.arm_flip:
            qf2, _afe, _afw = self._arm_flip_check(side, tk._ik, tk.Tt_all[bi], qf2, budF)
            if _afw:
                return None, _afw
            if _afe is not None:
                ep99 = _afe
                stretch = VST.total_stretch(qf2, budF, a.dp_safety, floor=self._ff(1, len(qf2)))
                jm_ = float(np.linalg.norm(np.diff(qf2, axis=0), axis=1).max())
                with SCL.AP.mesh_ruler():
                    _afp = SCT.desk_penetration_t(
                        self._TCD[side],
                        torch.tensor(qf2[None], dtype=torch.float64, device=DEV),
                        z_off=torch.tensor([float(plc[b]["dzm"])], dtype=torch.float64, device=DEV),
                        desk_xy=self.DESK_XY,
                    )[0]
        pen_, _pf, _plk = _pen_pre[(bi, m_)] if _afp is None else _afp
        if pen_ * 1000.0 > SCL.DESK_SURF_PEN_MM:
            return None, f"{'torso_pen' if _plk == SCL.TORSO_LINK else 'desk_pen'}{pen_ * 1000:.0f}mm"
        sw_seed = self._swivel_win(side, qf2)
        if sw_seed > a.swivel_max_deg:
            return None, f"swivel{sw_seed:.0f}°>{a.swivel_max_deg:.0f}°"
        _f0ok, _f0w = self._f0_seed_ok(f0g, side, qf2[0], b, plc)
        if not _f0ok:
            return None, _f0w
        return (sw_seed, qf2, ep99, stretch, pen_, jm_), None

    def _tfm_select(self, tk, QQ, alive, _vs_pre, _pen_pre):
        """Check each candidate's tried seeds (error → stretch → jump → penetration → swivel → f0_pen) and adopt the
        passer with the smallest swivel. Failed rescue-eligible candidates are polished in ONE batched GPU + collision
        pass (zero serial per-candidate round trips). Returns candidate indices for the next side (new_act)."""
        side, act = tk.side, tk.act
        r_ok, r_met, r_q, r_err = tk.r_ok, tk.r_met, tk.r_q, tk.r_err
        f0g = self._ensure_f0_guard() if hasattr(self, "_ensure_f0_guard") else None
        new_act = []
        need_rescue = []  # (bi, b, vs, order_m, tries, fail_met)
        for bi, b in enumerate(act):
            if not alive[bi]:
                continue
            vs, order_m, tries = _vs_pre[bi]
            fail_met = None
            passing = []
            for m_ in tries:
                ok_tup, why = self._tfm_eval_seed(
                    tk, bi, b, m_, QQ[bi, m_].astype(np.float64), float(vs[m_]), _pen_pre, f0g
                )
                if ok_tup is None:
                    fail_met = fail_met or {side: why}
                    continue
                passing.append(ok_tup)
            if passing:
                sw_, qf2, ep99, stretch, pen_, jm2_ = min(passing, key=lambda t: t[0])
                r_err[b][side] = ep99
                r_met[b][side] = (
                    f"stretch{stretch:.2f}x/{ep99:.0f}mm/pen{pen_ * 1000:+.0f}mm/swivel{sw_:.0f}°/jump{jm2_:.1f}"
                )
                r_q[b][side] = qf2
                new_act.append(b)
            else:
                need_rescue.append((bi, b, vs, order_m, tries, fail_met))

        rescued_map = {}
        if need_rescue and not self._ABL:
            rescued_map = self._tfm_nullspace_rescue_batch(tk, need_rescue, QQ, _pen_pre, f0g)

        for bi, b, vs, order_m, _tries, fail_met in need_rescue:
            passing = rescued_map.get(bi) or []
            if not passing:
                r_err[b][side] = float(vs[order_m[0]])
                r_ok[b] = False
                r_met[b] = fail_met or {side: f"error_p99={float(vs[order_m[0]]):.0f}mm"}
                continue
            sw_, qf2, ep99, stretch, pen_, jm2_ = min(passing, key=lambda t: t[0])
            r_err[b][side] = ep99
            r_met[b][side] = (
                f"stretch{stretch:.2f}x/{ep99:.0f}mm/pen{pen_ * 1000:+.0f}mm/swivel{sw_:.0f}°/jump{jm2_:.1f}"
            )
            r_q[b][side] = qf2
            new_act.append(b)
        return new_act

    def _tfm_nullspace_pick_cands(self, tk, need_rescue: list, QQ, _pen_pre):
        """Select up to 8 nullspace-recoverable (best seed per cell) candidates and pack their batch arrays."""
        a = self.a
        elig = []
        for bi, b, vs, _order_m, tries, _fail_met in need_rescue:
            cands = [
                m_
                for m_ in tries
                if vs[m_] <= a.dp_err_mm
                and ((bi, m_) not in _pen_pre or _pen_pre[(bi, m_)][0] * 1000.0 <= 40.0)
            ]
            if not cands:
                continue
            m_best = min(cands, key=lambda m_: (_pen_pre[(bi, m_)][0] if (bi, m_) in _pen_pre else 0.0, vs[m_]))
            best_pen = _pen_pre[(bi, m_best)][0] if (bi, m_best) in _pen_pre else 0.0
            elig.append(((best_pen, float(vs[m_best])), bi, b, [m_best]))
        if not elig:
            return None
        elig.sort(key=lambda x: x[0])
        q_list, T_idx, z_safe_list, dzm_list, meta = [], [], [], [], []
        for _sc, bi, b, cands in elig[:8]:
            dzm = float(tk.plc[b]["dzm"])
            zs = (float(tk.S["desk_rel"]) - dzm + 0.18) if self._SCENE == "table" else None
            for m_ in cands:
                q_list.append(QQ[bi, m_])
                T_idx.append(bi)
                dzm_list.append(dzm)
                if zs is not None:
                    z_safe_list.append(zs)
                meta.append((bi, b))
        return q_list, T_idx, z_safe_list, dzm_list, meta

    def _tfm_nullspace_accept(self, tk, pre_ok, pens, dzm_list, f0g, ffl) -> dict[int, list]:
        """Run arm-flip check, swivel bound, and f0 seed guard on pre-filtered nullspace candidates."""
        a, side, budF = self.a, tk.side, tk.budF
        out: dict[int, list] = {}
        for k, (i, bi, b, qf2, ep99, stretch, jm_) in enumerate(pre_ok):
            pen_, _pf, _plk = pens[k]
            if pen_ * 1000.0 > SCL.DESK_SURF_PEN_MM:
                continue
            if a.arm_flip:
                qf2, _afe, _afw = self._arm_flip_check(side, tk._ik, tk.Tt_all[bi], qf2, budF)
                if _afw:
                    continue
                if _afe is not None:
                    ep99 = _afe
                    stretch = VST.total_stretch(qf2, budF, a.dp_safety, floor=ffl)
                    jm_ = float(np.linalg.norm(np.diff(qf2, axis=0), axis=1).max())
                    if ep99 > a.dp_err_mm or stretch > a.dp_max_stretch or (a.jump_max > 0 and jm_ > a.jump_max):
                        continue
                    with SCL.AP.mesh_ruler():
                        pen_, _pf, _plk = SCT.desk_penetration_t(
                            self._TCD[side],
                            torch.tensor(qf2[None], dtype=torch.float64, device=DEV),
                            z_off=torch.tensor([dzm_list[i]], dtype=torch.float64, device=DEV),
                            desk_xy=self.DESK_XY,
                        )[0]
            if pen_ * 1000.0 > SCL.DESK_SURF_PEN_MM:
                continue
            sw_seed = self._swivel_win(side, qf2)
            if sw_seed > a.swivel_max_deg or not self._f0_seed_ok(f0g, side, qf2[0], b, tk.plc)[0]:
                continue
            out.setdefault(bi, []).append((sw_seed, qf2, ep99, stretch, pen_, jm_))
        return out

    def _tfm_nullspace_rescue_batch(self, tk, need_rescue: list, QQ, _pen_pre, f0g=None) -> dict[int, list]:
        """Batched C² + 7-DoF nullspace (elbow-up + torso repulsion + swivel smoothing) rescue across all failed
        rescue-eligible candidates of a `track_full_multi` call in ONE GPU call + ONE batched collision check."""
        a, side, budF, T2 = self.a, tk.side, tk.budF, tk.T2
        if T2 <= 2 or not hasattr(tk._ik, "polish_nullspace"):
            return {}
        packed = self._tfm_nullspace_pick_cands(tk, need_rescue, QQ, _pen_pre)
        if packed is None:
            return {}
        q_list, T_idx, z_safe_list, dzm_list, meta = packed

        N = len(q_list)
        q_in = torch.tensor(np.stack(q_list), dtype=DT, device=DEV)
        T_in = tk.Tt_all[torch.tensor(T_idx, dtype=torch.long, device=DEV)]
        z_safe_arr = np.asarray(z_safe_list, dtype=np.float64) if z_safe_list else None
        CH = max(1, 24576 // max(1, T2))
        q_outs, e_outs = [], []
        for c0 in range(0, N, CH):
            c1 = min(N, c0 + CH)
            zs_c = None if z_safe_arr is None else z_safe_arr[c0:c1]
            qp_c, pe_c, _ = tk._ik.polish_nullspace(T_in[c0:c1], q_in[c0:c1], z_safe=zs_c, torso_repel=True)
            q_outs.append(qp_c.detach().cpu().numpy().astype(np.float64))
            e_outs.append(pe_c.detach().cpu().numpy().astype(np.float64) * 1000.0)
        q_np, e_np = np.concatenate(q_outs, axis=0), np.concatenate(e_outs, axis=0)

        ffl = self._ff(1, T2)
        pre_ok = []
        for i in range(N):
            qf2 = q_np[i]
            ep99 = VST.weighted_p99(e_np[i], qf2, budF, a.dp_safety, floor=ffl)
            if ep99 > a.dp_err_mm:
                continue
            stretch = VST.total_stretch(qf2, budF, a.dp_safety, floor=ffl)
            if stretch > a.dp_max_stretch:
                continue
            jm_ = float(np.linalg.norm(np.diff(qf2, axis=0), axis=1).max())
            if a.jump_max > 0 and jm_ > a.jump_max:
                continue
            pre_ok.append((i, meta[i][0], meta[i][1], qf2, ep99, stretch, jm_))
        if not pre_ok:
            return {}

        with SCL.AP.mesh_ruler():
            pens = SCT.desk_penetration_t(
                self._TCD[side],
                torch.tensor(np.stack([x[3] for x in pre_ok]), dtype=torch.float64, device=DEV),
                z_off=torch.tensor([dzm_list[x[0]] for x in pre_ok], dtype=torch.float64, device=DEV),
                desk_xy=self.DESK_XY,
            )
        return self._tfm_nullspace_accept(tk, pre_ok, pens, dzm_list, f0g, ffl)
