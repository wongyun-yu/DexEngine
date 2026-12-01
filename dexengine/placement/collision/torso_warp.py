"""Fused FP32 Warp kernel for Stage 2 torso collision filtering (torso_torch.torso_filter_sd_t).

Replaces FP64 Python loops, 8-corner SDF gathers, torch.compile in-hull bounds, and 2x torch.nonzero
host syncs per body with a single zero-sync Warp kernel per body (max |delta| ~1.2e-6 m vs the FP64
reference). Uses a conservative 10 um margin on SKIP_M so no near-collision pose is ever pruned relative to FP64.
"""
# ruff: noqa: UP018  (float()/int() inside Warp kernels declare mutable typed locals)
# Note: keep evaluated (not postponed) annotations so Warp @wp.func/@wp.kernel resolve `wp.*` cleanly.

import torch

from dexengine.core import runtime_env as RE

FP32_SKIP_MARGIN_M = 1e-5  # +10 um conservative guard (~8x FP32 rounding) on SKIP_M for zero false negatives
_MOD: dict = {}


def _make_helpers(wp):
    @wp.func
    def _trilin(
        val: wp.array3d(dtype=float),
        lo: wp.vec3,
        h: float,
        dx: int,
        dy: int,
        dz: int,
        margin: float,
        p: wp.vec3,
    ) -> float:
        ux = (p[0] - lo[0]) / h
        uy = (p[1] - lo[1]) / h
        uz = (p[2] - lo[2]) / h
        ix = int(wp.floor(ux))
        iy = int(wp.floor(uy))
        iz = int(wp.floor(uz))
        if ix >= 0 and ix <= dx - 2 and iy >= 0 and iy <= dy - 2 and iz >= 0 and iz <= dz - 2:
            fx = ux - float(ix)
            fy = uy - float(iy)
            fz = uz - float(iz)
            c00 = val[ix, iy, iz] * (1.0 - fx) + val[ix + 1, iy, iz] * fx
            c10 = val[ix, iy + 1, iz] * (1.0 - fx) + val[ix + 1, iy + 1, iz] * fx
            c01 = val[ix, iy, iz + 1] * (1.0 - fx) + val[ix + 1, iy, iz + 1] * fx
            c11 = val[ix, iy + 1, iz + 1] * (1.0 - fx) + val[ix + 1, iy + 1, iz + 1] * fx
            c0 = c00 * (1.0 - fy) + c10 * fy
            c1 = c01 * (1.0 - fy) + c11 * fy
            return c0 * (1.0 - fz) + c1 * fz
        hx = lo[0] + h * float(dx - 1)
        hy = lo[1] + h * float(dy - 1)
        hz = lo[2] + h * float(dz - 1)
        ex = wp.max(wp.max(lo[0] - p[0], p[0] - hx), 0.0)
        ey = wp.max(wp.max(lo[1] - p[1], p[1] - hy), 0.0)
        ez = wp.max(wp.max(lo[2] - p[2], p[2] - hz), 0.0)
        return margin + wp.sqrt(ex * ex + ey * ey + ez * ez)

    @wp.func
    def _min_hull_sd(
        rt: wp.mat33,
        t: wp.vec3,
        tverts: wp.array(dtype=wp.vec3),
        n_tv: int,
        eq: wp.array(dtype=wp.vec4),
        n_eq: int,
    ) -> float:
        best = float(1e9)
        for tv_i in range(n_tv):
            pb = rt * (tverts[tv_i] - t)
            mx = float(-1e9)
            for e_i in range(n_eq):
                e = eq[e_i]
                s = e[0] * pb[0] + e[1] * pb[1] + e[2] * pb[2] + e[3]
                if s > mx:
                    mx = s
            if mx < best:
                best = mx
        return best

    return _trilin, _min_hull_sd


def _get_kernel():
    if _MOD:
        return _MOD
    wp = RE.warp()
    wp.init()
    _trilin, _min_hull_sd = _make_helpers(wp)

    @wp.kernel(enable_backward=False)
    def _torso_body_kernel(
        r_arr: wp.array(dtype=wp.mat33),
        t_arr: wp.array(dtype=wp.vec3),
        pts: wp.array(dtype=wp.vec3),
        n_pts: int,
        ctr: wp.vec3,
        rad: float,
        r_body: float,
        skip_m: float,
        lb_eps: float,
        val: wp.array3d(dtype=float),
        lo: wp.vec3,
        h: float,
        dx: int,
        dy: int,
        dz: int,
        margin: float,
        tverts: wp.array(dtype=wp.vec3),
        n_tv: int,
        lb_eq: wp.array(dtype=wp.vec4),
        n_lb: int,
        eq: wp.array(dtype=wp.vec4),
        n_eq: int,
        out_sd: wp.array(dtype=float),
    ):
        i = wp.tid()
        rot = r_arr[i]
        tr = t_arr[i]
        cw = rot * ctr + tr
        sd = _trilin(val, lo, h, dx, dy, dz, margin, cw) - rad - r_body
        if sd < skip_m:
            v = float(1e9)
            for p_idx in range(n_pts):
                pw = rot * pts[p_idx] + tr
                d = _trilin(val, lo, h, dx, dy, dz, margin, pw) - r_body
                if d < v:
                    v = d
            if n_eq > 0:
                rt = wp.transpose(rot)
                lb_min = _min_hull_sd(rt, tr, tverts, n_tv, lb_eq, n_lb)
                if lb_min <= v + lb_eps:
                    ih_min = _min_hull_sd(rt, tr, tverts, n_tv, eq, n_eq)
                    if ih_min < v:
                        v = ih_min
            sd = v
        if sd < out_sd[i]:
            out_sd[i] = sd

    _MOD["wp"] = wp
    _MOD["kernel"] = _torso_body_kernel
    return _MOD


def build_warp_torso(tt: dict) -> dict:
    """Pre-pack FP32 contiguous tensors and Warp views from a torch_torso record on CUDA."""
    mod = _get_kernel()
    wp = mod["wp"]
    dev = tt["grids"][0]["val"].device
    dummy_eq = torch.zeros((1, 4), dtype=torch.float32, device=dev)
    dummy_eq_wp = wp.from_torch(dummy_eq, dtype=wp.vec4)

    grids = []
    for g in tt["grids"]:
        val32 = g["val"].float().contiguous()
        dims = [int(x) for x in g["dims"].tolist()]
        lo_t = g["lo"].tolist()
        grids.append(
            {
                "_keep": val32,
                "val": wp.from_torch(val32),
                "lo": wp.vec3(float(lo_t[0]), float(lo_t[1]), float(lo_t[2])),
                "h": float(g["h"]),
                "dims": dims,
                "margin": float(g["margin"]),
            }
        )
    tverts = []
    for tv in tt["tverts"]:
        tv32 = tv.float().contiguous()
        tverts.append({"_keep": tv32, "wp": wp.from_torch(tv32, dtype=wp.vec3), "n": int(tv32.shape[0])})

    bodies = []
    for b in tt["bodies"]:
        pts32 = b["pts"].float().contiguous()
        ctr_l = b["ctr"].tolist()
        eq_t = b["eq"].float().contiguous() if b["eq"] is not None else None
        lb_t = b["lb"].float().contiguous() if b["lb"] is not None else None
        bodies.append(
            {
                "k": b["k"],
                "gi": b["gi"],
                "_keep": (pts32, eq_t, lb_t),
                "pts": wp.from_torch(pts32, dtype=wp.vec3),
                "n_pts": int(pts32.shape[0]),
                "ctr": wp.vec3(float(ctr_l[0]), float(ctr_l[1]), float(ctr_l[2])),
                "rad": float(b["rad"]),
                "r": float(b["r"]),
                "eq": wp.from_torch(eq_t, dtype=wp.vec4) if eq_t is not None else dummy_eq_wp,
                "n_eq": int(eq_t.shape[0]) if eq_t is not None else 0,
                "lb": wp.from_torch(lb_t, dtype=wp.vec4) if lb_t is not None else dummy_eq_wp,
                "n_lb": int(lb_t.shape[0]) if lb_t is not None else 0,
            }
        )
    return {"grids": grids, "tverts": tverts, "bodies": bodies, "_dummy": dummy_eq}


def torso_filter_sd_warp(tt: dict, ts: torch.Tensor, skip_m: float, lb_eps: float) -> torch.Tensor:
    """Fused FP32 Warp torso signed-distance filter; zero host syncs, returns in ts.dtype."""
    wt = tt.get("_warp")
    if wt is None:
        wt = tt["_warp"] = build_warp_torso(tt)
    mod = _get_kernel()
    wp = mod["wp"]
    lead = ts.shape[:-3]
    tf32 = ts.reshape(-1, *ts.shape[-3:]).float()
    p_cnt = tf32.shape[0]
    dev = ts.device
    out32 = torch.full((p_cnt,), 1e9, dtype=torch.float32, device=dev)
    if p_cnt == 0:
        return out32.to(ts.dtype).reshape(lead)
    stream = wp.stream_from_torch(torch.cuda.current_stream(dev))
    out_wp = wp.from_torch(out32)
    skip_guard = float(skip_m) + FP32_SKIP_MARGIN_M
    lb_guard = float(lb_eps) + FP32_SKIP_MARGIN_M
    for b in wt["bodies"]:
        tk = tf32[:, b["k"]]
        rk = tk[:, :3, :3].contiguous()
        tr = tk[:, :3, 3].contiguous()
        g = wt["grids"][b["gi"]]
        tv = wt["tverts"][b["gi"]]
        dx, dy, dz = g["dims"]
        RE.launch(
            mod["kernel"],
            dim=p_cnt,
            inputs=[
                wp.from_torch(rk, dtype=wp.mat33),
                wp.from_torch(tr, dtype=wp.vec3),
                b["pts"],
                b["n_pts"],
                b["ctr"],
                b["rad"],
                b["r"],
                skip_guard,
                lb_guard,
                g["val"],
                g["lo"],
                g["h"],
                dx,
                dy,
                dz,
                g["margin"],
                tv["wp"],
                tv["n"],
                b["lb"],
                b["n_lb"],
                b["eq"],
                b["n_eq"],
            ],
            outputs=[out_wp],
            device=str(dev),
            stream=stream,
        )
    return out32.to(ts.dtype).reshape(lead)
