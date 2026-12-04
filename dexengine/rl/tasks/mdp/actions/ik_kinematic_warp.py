"""Open-loop iterative active-set clamped DLS kinematic IK (7-DoF arm).

Solves the 7-DoF arm pose target in the arm-chain frame from a kinematic reference seed ``q_seed`` (e.g.
``q_ref(t + lookahead)``) without reading the lagging physical joint state ``q_actual``. Used when an identified
compliant arm plant is active so impedance lag does not feed back through 1-step linearized DLS IK.
"""

from __future__ import annotations

import torch

_WP_MOD = None
_KIN_IK_KERNEL = None
_KIN_VIEW_CACHE: dict[int, tuple] = {}


def mat33_to_quat_wxyz(mat: torch.Tensor) -> torch.Tensor:
    """Convert (..., 3, 3) rotation matrices to unit quaternions (..., 4) wxyz (Shepperd's method, no Isaac dep)."""
    m = mat.to(torch.float64)
    orig_shape = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    out = torch.empty((m.shape[0], 4), dtype=torch.float64, device=m.device)
    for i in range(m.shape[0]):
        r = m[i]
        tr = float(r[0, 0] + r[1, 1] + r[2, 2])
        if tr > 0.0:
            s = (tr + 1.0) ** 0.5 * 2.0
            w, x, y, z = (
                0.25 * s,
                float(r[2, 1] - r[1, 2]) / s,
                float(r[0, 2] - r[2, 0]) / s,
                float(r[1, 0] - r[0, 1]) / s,
            )
        elif float(r[0, 0]) > float(r[1, 1]) and float(r[0, 0]) > float(r[2, 2]):
            s = (1.0 + float(r[0, 0] - r[1, 1] - r[2, 2])) ** 0.5 * 2.0
            w, x, y, z = (
                float(r[2, 1] - r[1, 2]) / s,
                0.25 * s,
                float(r[0, 1] + r[1, 0]) / s,
                float(r[0, 2] + r[2, 0]) / s,
            )
        elif float(r[1, 1]) > float(r[2, 2]):
            s = (1.0 + float(r[1, 1] - r[0, 0] - r[2, 2])) ** 0.5 * 2.0
            w, x, y, z = (
                float(r[0, 2] - r[2, 0]) / s,
                float(r[0, 1] + r[1, 0]) / s,
                0.25 * s,
                float(r[1, 2] + r[2, 1]) / s,
            )
        else:
            s = (1.0 + float(r[2, 2] - r[0, 0] - r[1, 1])) ** 0.5 * 2.0
            w, x, y, z = (
                float(r[1, 0] - r[0, 1]) / s,
                float(r[0, 2] + r[2, 0]) / s,
                float(r[1, 2] + r[2, 1]) / s,
                0.25 * s,
            )
        n = (w * w + x * x + y * y + z * z) ** 0.5
        out[i] = torch.tensor([w / n, x / n, y / n, z / n], dtype=torch.float64, device=m.device)
    return out.reshape(*orig_shape, 4).to(mat.dtype)


def _make_wp_kin_iter(wp, Mat67, Mat73, Vec7, _qmul, _qmat, _pose_err6, _cholesky_solve6):
    @wp.func
    def _kin_ik_iter(
        c_pos: wp.array(dtype=wp.vec3f),
        c_rot_q: wp.array(dtype=wp.vec4f),
        c_axis: wp.array(dtype=wp.vec3f),
        des_p: wp.vec3,
        des_q: wp.vec4,
        q: Vec7,
        q_lo: wp.array(dtype=wp.float32),
        q_hi: wp.array(dtype=wp.float32),
        lambda_sq: float,
    ) -> Vec7:
        orig = Mat73()
        axes = Mat73()
        p = wp.vec3(0.0, 0.0, 0.0)
        q_rot = wp.vec4(1.0, 0.0, 0.0, 0.0)
        for c in range(7):
            p = p + _qmat(q_rot) * c_pos[c]
            q_frame = _qmul(q_rot, c_rot_q[c])
            ax = c_axis[c]
            z_c = _qmat(q_frame) * ax
            for k in range(3):
                orig[c, k] = p[k]
                axes[c, k] = z_c[k]
            half = 0.5 * q[c]
            sh = wp.sin(half)
            ch = wp.cos(half)
            q_rot = _qmul(q_frame, wp.vec4(ch, sh * ax[0], sh * ax[1], sh * ax[2]))

        err = _pose_err6(p, q_rot, des_p, des_q)
        J = Mat67()
        for c in range(7):
            zc = wp.vec3(axes[c, 0], axes[c, 1], axes[c, 2])
            oc = wp.vec3(orig[c, 0], orig[c, 1], orig[c, 2])
            vl = wp.cross(zc, p - oc)
            for k in range(3):
                J[k, c] = vl[k]
                J[k + 3, c] = zc[k]
            g_c = vl[0] * err[0] + vl[1] * err[1] + vl[2] * err[2] + zc[0] * err[3] + zc[1] * err[4] + zc[2] * err[5]
            if (q[c] <= q_lo[c] + 1.0e-5 and g_c < 0.0) or (q[c] >= q_hi[c] - 1.0e-5 and g_c > 0.0):
                for r in range(6):
                    J[r, c] = 0.0

        y = _cholesky_solve6(J, err, lambda_sq)
        q_next = Vec7()
        for c in range(7):
            dq_c = 0.0
            for r in range(6):
                dq_c = dq_c + J[r, c] * y[r]
            q_next[c] = wp.clamp(q[c] + wp.clamp(dq_c, -0.5, 0.5), q_lo[c], q_hi[c])
        return q_next

    return _kin_ik_iter


def _get_kin_kernel():
    global _WP_MOD, _KIN_IK_KERNEL
    if _KIN_IK_KERNEL is not None:
        return _WP_MOD, _KIN_IK_KERNEL
    from dexengine.rl.tasks.mdp.actions.ik_warp import _get_kernel, _make_wp_helpers  # noqa: PLC0415

    wp, _ = _get_kernel()
    Mat66 = wp.types.matrix(shape=(6, 6), dtype=wp.float32)
    Mat67 = wp.types.matrix(shape=(6, 7), dtype=wp.float32)
    Mat73 = wp.types.matrix(shape=(7, 3), dtype=wp.float32)
    Vec6 = wp.types.vector(length=6, dtype=wp.float32)
    Vec7 = wp.types.vector(length=7, dtype=wp.float32)
    _qmul, _qmat, _pose_err6, _cholesky_solve6 = _make_wp_helpers(wp, Mat66, Mat67, Vec6)
    _kin_ik_iter = _make_wp_kin_iter(wp, Mat67, Mat73, Vec7, _qmul, _qmat, _pose_err6, _cholesky_solve6)

    @wp.kernel
    def _kinematic_ik_7dof_kernel(
        c_pos: wp.array(dtype=wp.vec3f),
        c_rot_q: wp.array(dtype=wp.vec4f),
        c_axis: wp.array(dtype=wp.vec3f),
        base_pos_b: wp.vec3f,
        base_q_inv: wp.vec4f,
        des_pos_b: wp.array2d(dtype=wp.float32),
        des_quat_b: wp.array2d(dtype=wp.float32),
        q_seed: wp.array2d(dtype=wp.float32),
        q_lo: wp.array(dtype=wp.float32),
        q_hi: wp.array(dtype=wp.float32),
        lambda_sq: float,
        n_iters: int,
        out_q: wp.array2d(dtype=wp.float32),
    ):
        i = wp.tid()
        R_bi = _qmat(base_q_inv)
        dp = wp.vec3(
            des_pos_b[i, 0] - base_pos_b[0],
            des_pos_b[i, 1] - base_pos_b[1],
            des_pos_b[i, 2] - base_pos_b[2],
        )
        des_p = R_bi * dp
        dq_b = wp.vec4(des_quat_b[i, 0], des_quat_b[i, 1], des_quat_b[i, 2], des_quat_b[i, 3])
        des_q = _qmul(base_q_inv, dq_b)
        q = Vec7()
        for c in range(7):
            q[c] = wp.clamp(q_seed[i, c], q_lo[c], q_hi[c])
        for _it in range(n_iters):
            q = _kin_ik_iter(c_pos, c_rot_q, c_axis, des_p, des_q, q, q_lo, q_hi, lambda_sq)
        for c in range(7):
            out_q[i, c] = q[c]

    _WP_MOD, _KIN_IK_KERNEL = wp, _kinematic_ik_7dof_kernel
    return wp, _KIN_IK_KERNEL


def _cached_kin_model_views(wp, model, dev: torch.device):
    key = id(model)
    cached = _KIN_VIEW_CACHE.get(key)
    if cached is None or cached[0] != dev:
        t_pos = model.pos.to(dtype=torch.float32, device=dev).contiguous()
        t_rot_q = mat33_to_quat_wxyz(model.rot).to(dtype=torch.float32, device=dev).contiguous()
        t_axis = model.axis.to(dtype=torch.float32, device=dev).contiguous()
        cached = (
            dev,
            (t_pos, t_rot_q, t_axis),
            wp.from_torch(t_pos, dtype=wp.vec3f),
            wp.from_torch(t_rot_q, dtype=wp.vec4f),
            wp.from_torch(t_axis, dtype=wp.vec3f),
        )
        _KIN_VIEW_CACHE[key] = cached
    return cached[2], cached[3], cached[4]


def _quat_wxyz_to_mat33(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def _solve_kinematic_ik_7dof_torch(
    model,
    base_pos_b,
    base_quat_b,
    des_pos_b: torch.Tensor,
    des_quat_b: torch.Tensor,
    q_seed: torch.Tensor,
    q_lo: torch.Tensor,
    q_hi: torch.Tensor,
    lambda_val: float,
    n_iters: int = 6,
) -> torch.Tensor:
    """Reference PyTorch open-loop iterative active-set clamped DLS IK (CPU fallback & parity oracle)."""
    dev = des_pos_b.device
    bp = torch.as_tensor(base_pos_b, dtype=torch.float64, device=dev)
    bq = torch.as_tensor(base_quat_b, dtype=torch.float64, device=dev)
    bq = bq / bq.norm().clamp(min=1e-12)
    R_base = _quat_wxyz_to_mat33(bq)
    des_p = (des_pos_b.to(torch.float64) - bp[None]) @ R_base
    dq_b = des_quat_b.to(torch.float64)
    dq_b = dq_b / dq_b.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    des_R = torch.matmul(R_base.T[None], _quat_wxyz_to_mat33(dq_b))

    lo = q_lo.to(dtype=torch.float64, device=dev)
    hi = q_hi.to(dtype=torch.float64, device=dev)
    q = torch.clamp(q_seed.to(dtype=torch.float64, device=dev), lo, hi)
    I6 = torch.eye(6, dtype=torch.float64, device=dev)[None] * (float(lambda_val) ** 2)

    for _ in range(n_iters):
        origins, axes, rots = model.kinematics(q)
        p, ee_R = origins[:, 6], rots[:, 6]
        Re = torch.bmm(des_R, ee_R.transpose(1, 2))
        skew = 0.5 * torch.stack([Re[:, 2, 1] - Re[:, 1, 2], Re[:, 0, 2] - Re[:, 2, 0], Re[:, 1, 0] - Re[:, 0, 1]], -1)
        sin_a = skew.norm(dim=-1, keepdim=True)
        cos_a = (0.5 * (Re[:, 0, 0] + Re[:, 1, 1] + Re[:, 2, 2] - 1.0)).clamp(-1.0, 1.0).unsqueeze(-1)
        ang = torch.atan2(sin_a, cos_a)
        rot_err = skew * torch.where(sin_a > 1e-6, ang / sin_a.clamp(min=1e-6), torch.ones_like(sin_a))
        err = torch.cat([des_p - p, rot_err], dim=-1)

        jv = torch.linalg.cross(axes, p[:, None, :] - origins).transpose(1, 2)
        J = torch.cat([jv, axes.transpose(1, 2)], dim=1)
        grad = torch.bmm(J.transpose(1, 2), err.unsqueeze(-1)).squeeze(-1)
        pinned = ((q <= lo[None] + 1e-5) & (grad < 0.0)) | ((q >= hi[None] - 1e-5) & (grad > 0.0))
        J = torch.where(pinned[:, None, :], torch.zeros_like(J), J)

        y_sol = torch.linalg.solve(torch.bmm(J, J.transpose(1, 2)) + I6, err.unsqueeze(-1))
        dq = torch.bmm(J.transpose(1, 2), y_sol).squeeze(-1).clamp(-0.5, 0.5)
        q = torch.clamp(q + dq, lo, hi)
    return q.to(dtype=des_pos_b.dtype)


def solve_kinematic_ik_7dof(
    model,
    base_pos_b,
    base_quat_b,
    des_pos_b: torch.Tensor,
    des_quat_b: torch.Tensor,
    q_seed: torch.Tensor,
    q_lo: torch.Tensor,
    q_hi: torch.Tensor,
    lambda_val: float,
    *,
    n_iters: int = 6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Open-loop iterative active-set clamped DLS IK for a 7-DoF arm (no q_actual lag feedback)."""
    n = des_pos_b.shape[0]
    if not des_pos_b.is_cuda:
        res = _solve_kinematic_ik_7dof_torch(
            model, base_pos_b, base_quat_b, des_pos_b, des_quat_b, q_seed, q_lo, q_hi, lambda_val, n_iters=n_iters
        )
        if out is not None:
            out.copy_(res)
            return out
        return res

    wp, kernel = _get_kin_kernel()
    dev = des_pos_b.device
    if out is None or out.shape != (n, 7) or out.device != dev:
        out = torch.empty((n, 7), dtype=torch.float32, device=dev)
    wp_cpos, wp_crotq, wp_caxis = _cached_kin_model_views(wp, model, dev)

    bp = base_pos_b.detach().cpu().tolist() if isinstance(base_pos_b, torch.Tensor) else base_pos_b
    bq = base_quat_b.detach().cpu().tolist() if isinstance(base_quat_b, torch.Tensor) else base_quat_b
    bn = max((bq[0] * bq[0] + bq[1] * bq[1] + bq[2] * bq[2] + bq[3] * bq[3]) ** 0.5, 1e-12)
    base_pos_v = wp.vec3f(float(bp[0]), float(bp[1]), float(bp[2]))
    base_q_inv_v = wp.vec4f(float(bq[0] / bn), float(-bq[1] / bn), float(-bq[2] / bn), float(-bq[3] / bn))

    des_p_c = des_pos_b if des_pos_b.is_contiguous() else des_pos_b.contiguous()
    des_q_c = des_quat_b if des_quat_b.is_contiguous() else des_quat_b.contiguous()
    seed_c = q_seed if q_seed.is_contiguous() else q_seed.contiguous()
    lo_c = (
        q_lo
        if q_lo.is_cuda and q_lo.dtype == torch.float32 and q_lo.is_contiguous()
        else q_lo.to(dtype=torch.float32, device=dev).contiguous()
    )
    hi_c = (
        q_hi
        if q_hi.is_cuda and q_hi.dtype == torch.float32 and q_hi.is_contiguous()
        else q_hi.to(dtype=torch.float32, device=dev).contiguous()
    )

    from dexengine.core import runtime_env as RE  # noqa: PLC0415

    RE.launch(
        kernel,
        dim=n,
        inputs=[
            wp_cpos,
            wp_crotq,
            wp_caxis,
            base_pos_v,
            base_q_inv_v,
            wp.from_torch(des_p_c, dtype=wp.float32),
            wp.from_torch(des_q_c, dtype=wp.float32),
            wp.from_torch(seed_c, dtype=wp.float32),
            wp.from_torch(lo_c, dtype=wp.float32),
            wp.from_torch(hi_c, dtype=wp.float32),
            float(lambda_val * lambda_val),
            int(n_iters),
            wp.from_torch(out, dtype=wp.float32),
        ],
        device=wp.device_from_torch(dev),
        stream=wp.stream_from_torch(torch.cuda.current_stream(dev)),
    )
    return out
