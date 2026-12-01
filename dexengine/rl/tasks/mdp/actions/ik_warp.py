"""Fused NVIDIA Warp 6x6 Cholesky Damped-Least-Squares (DLS) arm IK kernel.

Replaces the per-substep PyTorch/cuBLAS/cuSOLVER sequence in ``ArmKinematicsMixin._apply_arm``
(``subtract_frame_transforms`` + Jacobian world->root ``bmm`` + ``compute_pose_error`` + ``torch.inverse(6x6)``
+ 2x ``bmm`` + optional feedforward ``lead_dq`` addition) with a single zero-copy register-resident Warp launch
(1 thread per env, reads directly from PhysX body/joint/Jacobian buffers, 0 intermediate GPU allocations).
"""

from typing import Optional

import torch

_WP_MOD = None
_IK_KERNEL = None
_ZERO_LEAD_CACHE: dict[tuple, torch.Tensor] = {}


def _make_wp_helpers(wp, Mat66, Mat67, Vec6):
    @wp.func
    def _qmul(a: wp.vec4, b: wp.vec4) -> wp.vec4:
        return wp.vec4(
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        )

    @wp.func
    def _qmat(q: wp.vec4) -> wp.mat33:
        w, x, y, z = q[0], q[1], q[2], q[3]
        return wp.mat33(
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        )

    @wp.func
    def _pose_err6(ee_p: wp.vec3, ee_q: wp.vec4, des_p: wp.vec3, des_q: wp.vec4) -> Vec6:
        en2 = ee_q[0] * ee_q[0] + ee_q[1] * ee_q[1] + ee_q[2] * ee_q[2] + ee_q[3] * ee_q[3]
        einv = 1.0 / wp.max(en2, 1.0e-12)
        ee_inv = wp.vec4(ee_q[0] * einv, -ee_q[1] * einv, -ee_q[2] * einv, -ee_q[3] * einv)
        q_err = _qmul(des_q, ee_inv)
        if q_err[0] < 0.0:
            q_err = -q_err
        mag = wp.sqrt(q_err[1] * q_err[1] + q_err[2] * q_err[2] + q_err[3] * q_err[3])
        half_ang = wp.atan2(mag, q_err[0])
        ang = 2.0 * half_ang
        if wp.abs(ang) > 1.0e-6:
            scale = wp.sin(half_ang) / ang
        else:
            scale = 0.5 - (ang * ang) / 48.0
        inv_s = 1.0 / scale
        return Vec6(
            des_p[0] - ee_p[0],
            des_p[1] - ee_p[1],
            des_p[2] - ee_p[2],
            q_err[1] * inv_s,
            q_err[2] * inv_s,
            q_err[3] * inv_s,
        )

    @wp.func
    def _cholesky_solve6(J: Mat67, err: Vec6, lambda_sq: float) -> Vec6:
        L = Mat66()
        for r in range(6):
            for c in range(r + 1):
                acc = lambda_sq if r == c else 0.0
                for k in range(7):
                    acc = acc + J[r, k] * J[c, k]
                for k in range(c):
                    acc = acc - L[r, k] * L[c, k]
                if r == c:
                    L[r, r] = wp.sqrt(wp.max(acc, 1.0e-12))
                else:
                    L[r, c] = acc / L[c, c]
        z = Vec6()
        for r in range(6):
            s = err[r]
            for k in range(r):
                s = s - L[r, k] * z[k]
            z[r] = s / L[r, r]
        y = Vec6()
        for r_rev in range(6):
            r = 5 - r_rev
            s = z[r]
            for k in range(r + 1, 6):
                s = s - L[k, r] * y[k]
            y[r] = s / L[r, r]
        return y

    return _qmul, _qmat, _pose_err6, _cholesky_solve6


def _get_kernel():
    global _WP_MOD, _IK_KERNEL
    if _IK_KERNEL is not None:
        return _WP_MOD, _IK_KERNEL
    from dexengine.core import runtime_env as RE  # noqa: PLC0415

    wp = RE.warp()
    wp.init()
    wp.set_module_options({"enable_backward": False})

    Mat66 = wp.types.matrix(shape=(6, 6), dtype=wp.float32)
    Mat67 = wp.types.matrix(shape=(6, 7), dtype=wp.float32)
    Vec6 = wp.types.vector(length=6, dtype=wp.float32)
    _qmul, _qmat, _pose_err6, _cholesky_solve6 = _make_wp_helpers(wp, Mat66, Mat67, Vec6)

    @wp.kernel
    def _dls_ik_7dof_indexed_kernel(
        body_pos_w: wp.array3d(dtype=wp.float32),
        body_quat_w: wp.array3d(dtype=wp.float32),
        ee_body_idx: int,
        root_pos_w: wp.array2d(dtype=wp.float32),
        root_quat_w: wp.array2d(dtype=wp.float32),
        des_pos_b: wp.array2d(dtype=wp.float32),
        des_quat_b: wp.array2d(dtype=wp.float32),
        jac_all: wp.array4d(dtype=wp.float32),
        jac_body_idx: int,
        joint_pos_all: wp.array2d(dtype=wp.float32),
        arm_jids: wp.array(dtype=wp.int32),
        lead_dq: wp.array2d(dtype=wp.float32),
        has_lead: int,
        lambda_sq: float,
        out_q: wp.array2d(dtype=wp.float32),
    ):
        i = wp.tid()
        rq = wp.vec4(root_quat_w[i, 0], root_quat_w[i, 1], root_quat_w[i, 2], root_quat_w[i, 3])
        rinv = 1.0 / wp.max(rq[0] * rq[0] + rq[1] * rq[1] + rq[2] * rq[2] + rq[3] * rq[3], 1.0e-12)
        rq_inv = wp.vec4(rq[0] * rinv, -rq[1] * rinv, -rq[2] * rinv, -rq[3] * rinv)
        R_inv = _qmat(rq_inv)

        dp_w = wp.vec3(
            body_pos_w[i, ee_body_idx, 0] - root_pos_w[i, 0],
            body_pos_w[i, ee_body_idx, 1] - root_pos_w[i, 1],
            body_pos_w[i, ee_body_idx, 2] - root_pos_w[i, 2],
        )
        ee_p = R_inv * dp_w
        eq_w = wp.vec4(
            body_quat_w[i, ee_body_idx, 0],
            body_quat_w[i, ee_body_idx, 1],
            body_quat_w[i, ee_body_idx, 2],
            body_quat_w[i, ee_body_idx, 3],
        )
        ee_q = _qmul(rq_inv, eq_w)
        des_p = wp.vec3(des_pos_b[i, 0], des_pos_b[i, 1], des_pos_b[i, 2])
        des_q = wp.vec4(des_quat_b[i, 0], des_quat_b[i, 1], des_quat_b[i, 2], des_quat_b[i, 3])
        err = _pose_err6(ee_p, ee_q, des_p, des_q)

        J = Mat67()
        for c in range(7):
            jid = arm_jids[c]
            vl = R_inv * wp.vec3(jac_all[i, jac_body_idx, 0, jid], jac_all[i, jac_body_idx, 1, jid], jac_all[i, jac_body_idx, 2, jid])
            va = R_inv * wp.vec3(jac_all[i, jac_body_idx, 3, jid], jac_all[i, jac_body_idx, 4, jid], jac_all[i, jac_body_idx, 5, jid])
            J[0, c] = vl[0]
            J[1, c] = vl[1]
            J[2, c] = vl[2]
            J[3, c] = va[0]
            J[4, c] = va[1]
            J[5, c] = va[2]

        y = _cholesky_solve6(J, err, lambda_sq)
        for c in range(7):
            dq_c = float(0.0)
            for r in range(6):
                dq_c = dq_c + J[r, c] * y[r]
            if has_lead != 0:
                dq_c = dq_c + lead_dq[i, c]
            out_q[i, c] = joint_pos_all[i, arm_jids[c]] + dq_c

    _WP_MOD, _IK_KERNEL = wp, _dls_ik_7dof_indexed_kernel
    return wp, _dls_ik_7dof_indexed_kernel


def solve_dls_ik_7dof_indexed(
    body_pos_w: torch.Tensor,
    body_quat_w: torch.Tensor,
    ee_body_idx: int,
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    des_pos_b: torch.Tensor,
    des_quat_b: torch.Tensor,
    jac_all: torch.Tensor,
    jac_body_idx: int,
    joint_pos_all: torch.Tensor,
    arm_jids_i32: torch.Tensor,
    lambda_val: float,
    *,
    lead_dq: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-copy fused DLS IK directly from full PhysX body/joint/Jacobian tensors (1 Warp launch)."""
    wp, kernel = _get_kernel()
    n = body_pos_w.shape[0]
    if out is None or out.shape != (n, 7) or out.device != body_pos_w.device:
        out = torch.empty((n, 7), dtype=torch.float32, device=body_pos_w.device)
    if lead_dq is None:
        key = (body_pos_w.device, n)
        lead_arr = _ZERO_LEAD_CACHE.get(key)
        if lead_arr is None:
            lead_arr = torch.zeros((n, 7), dtype=torch.float32, device=body_pos_w.device)
            _ZERO_LEAD_CACHE[key] = lead_arr
        has_lead = 0
    else:
        lead_arr = lead_dq if lead_dq.is_contiguous() else lead_dq.contiguous()
        has_lead = 1

    from dexengine.core import runtime_env as RE  # noqa: PLC0415

    wp_dev = wp.device_from_torch(body_pos_w.device)
    stream = wp.stream_from_torch(torch.cuda.current_stream(body_pos_w.device)) if body_pos_w.is_cuda else None
    RE.launch(
        kernel,
        dim=n,
        inputs=[
            wp.from_torch(body_pos_w, dtype=wp.float32),
            wp.from_torch(body_quat_w, dtype=wp.float32),
            int(ee_body_idx),
            wp.from_torch(root_pos_w, dtype=wp.float32),
            wp.from_torch(root_quat_w, dtype=wp.float32),
            wp.from_torch(des_pos_b, dtype=wp.float32),
            wp.from_torch(des_quat_b, dtype=wp.float32),
            wp.from_torch(jac_all, dtype=wp.float32),
            int(jac_body_idx),
            wp.from_torch(joint_pos_all, dtype=wp.float32),
            wp.from_torch(arm_jids_i32, dtype=wp.int32),
            wp.from_torch(lead_arr, dtype=wp.float32),
            has_lead,
            float(lambda_val * lambda_val),
            wp.from_torch(out, dtype=wp.float32),
        ],
        device=wp_dev,
        stream=stream,
    )
    return out
