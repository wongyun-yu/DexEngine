"""Fused GPU tip-to-object-surface nearest-point queries (Warp + 5-tip inverse rotation fallback).

Replaces rotating all P=2048 surface points + normals per env into world frame (33.6M vectors/step,
~537 MB peak temporary tensors) with inverse-rotating only the M=5 fingertips into object-local
frame and scanning local surface points in registers (0 MB intermediate tensor, ~14.6x faster on a
32 GiB GPU). Direct Euclidean squared-distance is within ~3e-8 m of float64, so the chosen nearest
point can differ from v0.2 where ``torch.cdist``'s matmul expansion error (~3e-4 m) exceeded the gap
between near-equidistant candidates (CPU fallback still uses ``torch.cdist``). Non-finite tip, object,
or joint-angle inputs propagate ``NaN`` rather than returning a sentinel distance.
"""
# ruff: noqa: UP018  (float()/int() inside Warp kernels declare mutable typed locals)
# Note: keep evaluated (not postponed) annotations so Warp @wp.kernel resolves `wp.*` cleanly.

import torch

from dexengine.core import runtime_env as RE

_KERNELS: dict = {}


def _make_indexed_kernel(wp):
    @wp.kernel(enable_backward=False)
    def _tip_nn_indexed(
        tips_w: wp.array2d(dtype=wp.vec3),
        obj_pos: wp.array(dtype=wp.vec3),
        obj_quat: wp.array(dtype=wp.vec4),
        pts_l: wp.array2d(dtype=wp.vec3),
        nrm_l: wp.array2d(dtype=wp.vec3),
        clip_ids: wp.array(dtype=wp.int32),
        p_len: int,
        want_nrm: int,
        out_d: wp.array2d(dtype=float),
        out_vec: wp.array2d(dtype=wp.vec3),
        out_nrm: wp.array2d(dtype=wp.vec3),
    ):
        i, m = wp.tid()
        c = clip_ids[i]
        rel = tips_w[i, m] - obj_pos[i]
        qw = obj_quat[i]
        q_inv = wp.quat(-qw[1], -qw[2], -qw[3], qw[0])
        q_fwd = wp.quat(qw[1], qw[2], qw[3], qw[0])
        tl = wp.quat_rotate(q_inv, rel)
        best_d2 = float(1e30)
        best_k = int(-1)
        for k in range(p_len):
            diff = pts_l[c, k] - tl
            d2 = wp.dot(diff, diff)
            if d2 < best_d2:
                best_d2 = d2
                best_k = k
        if best_k < 0:
            out_d[i, m] = wp.nan
            if want_nrm != 0:
                out_vec[i, m] = wp.vec3(wp.nan, wp.nan, wp.nan)
                out_nrm[i, m] = wp.vec3(wp.nan, wp.nan, wp.nan)
        else:
            out_d[i, m] = wp.sqrt(best_d2)
            if want_nrm != 0:
                out_vec[i, m] = wp.quat_rotate(q_fwd, pts_l[c, best_k] - tl)
                nw = wp.quat_rotate(q_fwd, nrm_l[c, best_k])
                nlen = wp.length(nw)
                out_nrm[i, m] = nw / wp.max(nlen, 1e-6)

    return _tip_nn_indexed


def _make_artic_kernel(wp):
    @wp.func
    def _rodrigues(ax: wp.vec3, c: float, s: float, v: wp.vec3) -> wp.vec3:
        return v * c + wp.cross(ax, v) * s + ax * (wp.dot(ax, v) * (1.0 - c))

    @wp.kernel(enable_backward=False)
    def _tip_nn_artic(
        tips_w: wp.array2d(dtype=wp.vec3),
        obj_pos: wp.array(dtype=wp.vec3),
        obj_quat: wp.array(dtype=wp.vec4),
        pts_l: wp.array2d(dtype=wp.vec3),
        nrm_l: wp.array2d(dtype=wp.vec3),
        moving: wp.array2d(dtype=wp.int32),
        axis: wp.array(dtype=wp.vec3),
        anchor: wp.array(dtype=wp.vec3),
        theta0: wp.array(dtype=float),
        is_slide: wp.array(dtype=wp.int32),
        theta: wp.array(dtype=float),
        clip_ids: wp.array(dtype=wp.int32),
        p_len: int,
        want_nrm: int,
        out_d: wp.array2d(dtype=float),
        out_vec: wp.array2d(dtype=wp.vec3),
        out_nrm: wp.array2d(dtype=wp.vec3),
    ):
        i, m = wp.tid()
        c = clip_ids[i]
        rel = tips_w[i, m] - obj_pos[i]
        qw = obj_quat[i]
        q_inv = wp.quat(-qw[1], -qw[2], -qw[3], qw[0])
        q_fwd = wp.quat(qw[1], qw[2], qw[3], qw[0])
        tl = wp.quat_rotate(q_inv, rel)
        d = theta[i] - theta0[c]
        ax = axis[c]
        anc = anchor[c]
        sl = is_slide[c]
        cd = wp.cos(d)
        sd = wp.sin(d)
        if sl != 0:
            tm = tl - ax * d
        else:
            tm = anc + _rodrigues(ax, cd, -sd, tl - anc)
        best_d2 = float(1e30)
        best_k = int(-1)
        best_m = int(0)
        if wp.isfinite(d):
            for k in range(p_len):
                ism = moving[c, k]
                qpt = tm if ism != 0 else tl
                diff = pts_l[c, k] - qpt
                d2 = wp.dot(diff, diff)
                if d2 < best_d2:
                    best_d2 = d2
                    best_k = k
                    best_m = ism
        if best_k < 0:
            out_d[i, m] = wp.nan
            if want_nrm != 0:
                out_vec[i, m] = wp.vec3(wp.nan, wp.nan, wp.nan)
                out_nrm[i, m] = wp.vec3(wp.nan, wp.nan, wp.nan)
        else:
            out_d[i, m] = wp.sqrt(best_d2)
            if want_nrm != 0:
                if best_m != 0:
                    v_loc = pts_l[c, best_k] - tm
                    n_loc = nrm_l[c, best_k]
                    if sl == 0:
                        v_loc = _rodrigues(ax, cd, sd, v_loc)
                        n_loc = _rodrigues(ax, cd, sd, n_loc)
                else:
                    v_loc = pts_l[c, best_k] - tl
                    n_loc = nrm_l[c, best_k]
                out_vec[i, m] = wp.quat_rotate(q_fwd, v_loc)
                nw = wp.quat_rotate(q_fwd, n_loc)
                out_nrm[i, m] = nw / wp.max(wp.length(nw), 1e-6)

    return _tip_nn_artic


def _make_batched_kernel(wp):
    @wp.kernel(enable_backward=False)
    def _tip_nn_batched(
        tips_w: wp.array2d(dtype=wp.vec3),
        obj_pos: wp.array(dtype=wp.vec3),
        obj_quat: wp.array(dtype=wp.vec4),
        pts_l: wp.array2d(dtype=wp.vec3),
        nrm_l: wp.array2d(dtype=wp.vec3),
        p_len: int,
        want_nrm: int,
        out_d: wp.array2d(dtype=float),
        out_vec: wp.array2d(dtype=wp.vec3),
        out_nrm: wp.array2d(dtype=wp.vec3),
    ):
        i, m = wp.tid()
        rel = tips_w[i, m] - obj_pos[i]
        qw = obj_quat[i]
        q_inv = wp.quat(-qw[1], -qw[2], -qw[3], qw[0])
        q_fwd = wp.quat(qw[1], qw[2], qw[3], qw[0])
        tl = wp.quat_rotate(q_inv, rel)
        best_d2 = float(1e30)
        best_k = int(-1)
        for k in range(p_len):
            diff = pts_l[i, k] - tl
            d2 = wp.dot(diff, diff)
            if d2 < best_d2:
                best_d2 = d2
                best_k = k
        if best_k < 0:
            out_d[i, m] = wp.nan
            if want_nrm != 0:
                out_vec[i, m] = wp.vec3(wp.nan, wp.nan, wp.nan)
                out_nrm[i, m] = wp.vec3(wp.nan, wp.nan, wp.nan)
        else:
            out_d[i, m] = wp.sqrt(best_d2)
            if want_nrm != 0:
                out_vec[i, m] = wp.quat_rotate(q_fwd, pts_l[i, best_k] - tl)
                nw = wp.quat_rotate(q_fwd, nrm_l[i, best_k])
                nlen = wp.length(nw)
                out_nrm[i, m] = nw / wp.max(nlen, 1e-6)

    return _tip_nn_batched


def _make_shared_kernel(wp):
    @wp.kernel(enable_backward=False)
    def _tip_nn_shared(
        tips_w: wp.array2d(dtype=wp.vec3),
        obj_pos: wp.array(dtype=wp.vec3),
        obj_quat: wp.array(dtype=wp.vec4),
        pts_l: wp.array(dtype=wp.vec3),
        nrm_l: wp.array(dtype=wp.vec3),
        p_len: int,
        want_nrm: int,
        out_d: wp.array2d(dtype=float),
        out_vec: wp.array2d(dtype=wp.vec3),
        out_nrm: wp.array2d(dtype=wp.vec3),
    ):
        i, m = wp.tid()
        rel = tips_w[i, m] - obj_pos[i]
        qw = obj_quat[i]
        q_inv = wp.quat(-qw[1], -qw[2], -qw[3], qw[0])
        q_fwd = wp.quat(qw[1], qw[2], qw[3], qw[0])
        tl = wp.quat_rotate(q_inv, rel)
        best_d2 = float(1e30)
        best_k = int(-1)
        for k in range(p_len):
            diff = pts_l[k] - tl
            d2 = wp.dot(diff, diff)
            if d2 < best_d2:
                best_d2 = d2
                best_k = k
        if best_k < 0:
            out_d[i, m] = wp.nan
            if want_nrm != 0:
                out_vec[i, m] = wp.vec3(wp.nan, wp.nan, wp.nan)
                out_nrm[i, m] = wp.vec3(wp.nan, wp.nan, wp.nan)
        else:
            out_d[i, m] = wp.sqrt(best_d2)
            if want_nrm != 0:
                out_vec[i, m] = wp.quat_rotate(q_fwd, pts_l[best_k] - tl)
                nw = wp.quat_rotate(q_fwd, nrm_l[best_k])
                nlen = wp.length(nw)
                out_nrm[i, m] = nw / wp.max(nlen, 1e-6)

    return _tip_nn_shared


def _get_kernels():
    if _KERNELS:
        return _KERNELS
    wp = RE.warp()
    wp.init()
    _KERNELS["wp"] = wp
    _KERNELS["batched"] = _make_batched_kernel(wp)
    _KERNELS["shared"] = _make_shared_kernel(wp)
    _KERNELS["indexed"] = _make_indexed_kernel(wp)
    _KERNELS["artic"] = _make_artic_kernel(wp)
    return _KERNELS


def _quat_rotate_torch(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    xyz = q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + q[..., :1] * t + torch.cross(xyz, t, dim=-1)


def _cpu_fallback(
    tips_w: torch.Tensor,
    obj_pos: torch.Tensor,
    obj_quat: torch.Tensor,
    pts_local: torch.Tensor,
    nrm_local: torch.Tensor | None,
):
    n_env, n_tips = tips_w.shape[:2]
    rel = tips_w - obj_pos.unsqueeze(1)
    q_exp = obj_quat.unsqueeze(1).expand(n_env, n_tips, 4)
    q_inv = torch.cat([q_exp[..., :1], -q_exp[..., 1:]], dim=-1)
    tips_l = _quat_rotate_torch(q_inv, rel)
    pts_b = pts_local if pts_local.dim() == 3 else pts_local.unsqueeze(0).expand(n_env, -1, -1)
    dist_mat = torch.cdist(tips_l, pts_b, p=2)
    min_d, idx = dist_mat.min(dim=-1)
    if nrm_local is None:
        return min_d, None, None
    idx3 = idx.unsqueeze(-1).expand(-1, -1, 3)
    near_pl = torch.gather(pts_b, 1, idx3)
    nrm_b = nrm_local if nrm_local.dim() == 3 else nrm_local.unsqueeze(0).expand(n_env, -1, -1)
    near_nl = torch.gather(nrm_b, 1, idx3)
    surf_vec_w = _quat_rotate_torch(q_exp, near_pl - tips_l)
    nrm_w = _quat_rotate_torch(q_exp, near_nl)
    nrm_w = nrm_w / nrm_w.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return min_d, surf_vec_w, nrm_w


def nearest_surface(
    tips_w: torch.Tensor,
    obj_pos: torch.Tensor,
    obj_quat: torch.Tensor,
    pts_local: torch.Tensor,
    nrm_local: torch.Tensor | None = None,
    clip_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Per-tip nearest object surface query.

    Args:
        tips_w: (N, M, 3) fingertip positions (env-local or world, same frame as obj_pos).
        obj_pos: (N, 3) object root position.
        obj_quat: (N, 4) object root quaternion (wxyz).
        pts_local: (P, 3), (N, P, 3), or (C, P, 3) (when ``clip_ids`` is provided) surface points.
        nrm_local: optional matching surface normals in object-local frame.
        clip_ids: optional (N,) per-env clip index into (C, P, 3) tables (zero-copy gather on GPU).

    Returns:
        (min_dist (N, M), surface_vec (N, M, 3) tip->surface or None, nearest_nrm (N, M, 3) or None).
    """
    if not tips_w.is_cuda:
        if clip_ids is not None and pts_local.dim() == 3:
            pts_local = pts_local[clip_ids]
            if nrm_local is not None:
                nrm_local = nrm_local[clip_ids]
        return _cpu_fallback(tips_w, obj_pos, obj_quat, pts_local, nrm_local)

    k = _get_kernels()
    wp = k["wp"]
    n_env, n_tips = tips_w.shape[:2]
    dev = tips_w.device
    tips_c = tips_w.contiguous()
    pos_c = obj_pos.contiguous()
    quat_c = obj_quat.contiguous()
    shared = pts_local.dim() == 2
    indexed = (not shared) and (clip_ids is not None)
    pts_c = pts_local.contiguous()
    p_len = int(pts_c.shape[0] if shared else pts_c.shape[1])
    want_nrm = 1 if nrm_local is not None else 0
    nrm_c = nrm_local.contiguous() if nrm_local is not None else pts_c
    out_d = torch.empty((n_env, n_tips), dtype=torch.float32, device=dev)
    out_vec = (
        torch.empty((n_env, n_tips, 3), dtype=torch.float32, device=dev)
        if want_nrm
        else torch.empty((1, 1, 3), dtype=torch.float32, device=dev)
    )
    out_nrm = torch.empty((n_env, n_tips, 3), dtype=torch.float32, device=dev) if want_nrm else out_vec
    inputs = [
        wp.from_torch(tips_c, dtype=wp.vec3),
        wp.from_torch(pos_c, dtype=wp.vec3),
        wp.from_torch(quat_c, dtype=wp.vec4),
        wp.from_torch(pts_c, dtype=wp.vec3),
        wp.from_torch(nrm_c, dtype=wp.vec3),
    ]
    if indexed:
        cids = clip_ids.to(device=dev, dtype=torch.int32).contiguous()
        inputs.append(wp.from_torch(cids, dtype=wp.int32))
        kern = k["indexed"]
    else:
        kern = k["shared"] if shared else k["batched"]
    inputs.extend([p_len, want_nrm])
    RE.launch(
        kern,
        dim=(n_env, n_tips),
        inputs=inputs,
        outputs=[
            wp.from_torch(out_d),
            wp.from_torch(out_vec, dtype=wp.vec3),
            wp.from_torch(out_nrm, dtype=wp.vec3),
        ],
        device=str(dev),
        stream=wp.stream_from_torch(torch.cuda.current_stream(dev)),
    )
    return (out_d, out_vec, out_nrm) if want_nrm else (out_d, None, None)


def _artic_cpu_fallback(tips_w, obj_pos, obj_quat, pts_local, nrm_local, artic_parts, theta, clip_ids):
    n_env = tips_w.shape[0]
    pts_b = (
        pts_local[clip_ids]
        if (clip_ids is not None and pts_local.dim() == 3)
        else (pts_local if pts_local.dim() == 3 else pts_local.unsqueeze(0).expand(n_env, -1, -1))
    )
    nrm_src = nrm_local if nrm_local is not None else torch.zeros_like(pts_local)
    nrm_b = (
        nrm_src[clip_ids]
        if (clip_ids is not None and nrm_src.dim() == 3)
        else (nrm_src if nrm_src.dim() == 3 else nrm_src.unsqueeze(0).expand(n_env, -1, -1))
    )
    p_posed, n_posed = artic_parts.pose(clip_ids, theta, pts_b, nrm_b)
    return _cpu_fallback(tips_w, obj_pos, obj_quat, p_posed, n_posed if nrm_local is not None else None)


def nearest_surface_artic(
    tips_w: torch.Tensor,
    obj_pos: torch.Tensor,
    obj_quat: torch.Tensor,
    pts_local: torch.Tensor,
    nrm_local: torch.Tensor | None,
    artic_parts,
    theta: torch.Tensor,
    clip_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Fused 5-tip inverse-transform articulated surface query (0 MB intermediate point-cloud allocation on GPU)."""
    n_env, n_tips = tips_w.shape[:2]
    dev = tips_w.device
    if not tips_w.is_cuda:
        return _artic_cpu_fallback(tips_w, obj_pos, obj_quat, pts_local, nrm_local, artic_parts, theta, clip_ids)

    k = _get_kernels()
    wp = k["wp"]
    rows = artic_parts.rows(clip_ids, n_env)
    pts_c = (pts_local.unsqueeze(0) if pts_local.dim() == 2 else pts_local).contiguous()
    if int(pts_c.shape[0]) == 1 and int(artic_parts.moving.shape[0]) > 1:
        raise ValueError(
            f"[ARTIC][surface] pts_local has 1 row while artic_parts has {artic_parts.moving.shape[0]} rows"
        )
    p_len = int(pts_c.shape[1])
    want_nrm = 1 if nrm_local is not None else 0
    nrm_c = (
        nrm_local.unsqueeze(0)
        if (nrm_local is not None and nrm_local.dim() == 2)
        else (nrm_local if nrm_local is not None else pts_c)
    ).contiguous()
    cids = rows.to(device=dev, dtype=torch.int32).contiguous()
    mov_i = getattr(artic_parts, "_moving_i32", None)
    if mov_i is None or mov_i.device != dev:
        mov_i = artic_parts._moving_i32 = artic_parts.moving.to(device=dev, dtype=torch.int32).contiguous()
        artic_parts._slide_i32 = artic_parts.slide.to(device=dev, dtype=torch.int32).contiguous()
    out_d = torch.empty((n_env, n_tips), dtype=torch.float32, device=dev)
    out_vec = (
        torch.empty((n_env, n_tips, 3), dtype=torch.float32, device=dev)
        if want_nrm
        else torch.empty((1, 1, 3), dtype=torch.float32, device=dev)
    )
    out_nrm = torch.empty((n_env, n_tips, 3), dtype=torch.float32, device=dev) if want_nrm else out_vec
    RE.launch(
        k["artic"],
        dim=(n_env, n_tips),
        inputs=[
            wp.from_torch(tips_w.contiguous(), dtype=wp.vec3),
            wp.from_torch(obj_pos.contiguous(), dtype=wp.vec3),
            wp.from_torch(obj_quat.contiguous(), dtype=wp.vec4),
            wp.from_torch(pts_c, dtype=wp.vec3),
            wp.from_torch(nrm_c, dtype=wp.vec3),
            wp.from_torch(mov_i, dtype=wp.int32),
            wp.from_torch(artic_parts.axis.contiguous(), dtype=wp.vec3),
            wp.from_torch(artic_parts.anchor.contiguous(), dtype=wp.vec3),
            wp.from_torch(artic_parts.theta0.contiguous(), dtype=wp.float32),
            wp.from_torch(artic_parts._slide_i32, dtype=wp.int32),
            wp.from_torch(theta.float().contiguous(), dtype=wp.float32),
            wp.from_torch(cids, dtype=wp.int32),
            p_len,
            want_nrm,
        ],
        outputs=[
            wp.from_torch(out_d),
            wp.from_torch(out_vec, dtype=wp.vec3),
            wp.from_torch(out_nrm, dtype=wp.vec3),
        ],
        device=str(dev),
        stream=wp.stream_from_torch(torch.cuda.current_stream(dev)),
    )
    return (out_d, out_vec, out_nrm) if want_nrm else (out_d, None, None)
