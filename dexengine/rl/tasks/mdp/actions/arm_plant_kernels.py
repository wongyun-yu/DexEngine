"""Fused CUDA Warp kernels for the identified arm plant (CommandPath + ArmModel + impedance torque law).

Loaded lazily when ``ArmPlant`` / ``CommandPath`` run on CUDA. Kinematics, gravity term, mass matrix and 6-sweep
cyclic Jacobi eigendecomposition run in float32 inside registers (zero FP64 pipeline contention on FP64-limited GPUs),
matching the reference PyTorch float64 ``ArmModel`` within < 5e-5 on D(q) and < 5e-4 N·m on torque. Uses
``dexengine.core.runtime_env`` (the single Warp import owner) with module-scoped ``enable_backward=False``.
"""

from __future__ import annotations

import torch

from dexengine.core import runtime_env

wp = runtime_env.warp()
wp.set_module_options({"enable_backward": False})

vec7f = wp.types.vector(7, wp.float32)
mat73f = wp.types.matrix((7, 3), wp.float32)
mat77f = wp.types.matrix((7, 7), wp.float32)


@wp.func
def _eye3_f() -> wp.mat33f:
    return wp.mat33f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


@wp.func
def _axis_rot_f(axis: wp.vec3f, q: wp.float32) -> wp.mat33f:
    x = axis[0]
    y = axis[1]
    z = axis[2]
    s = wp.sin(q)
    omc = wp.float32(1.0) - wp.cos(q)
    k = wp.mat33f(0.0, -z, y, z, 0.0, -x, -y, x, 0.0)
    return _eye3_f() + k * s + (k * k) * omc


@wp.func
def _sym_init_a(m: mat77f) -> mat77f:
    a = mat77f()
    for r in range(7):
        for c in range(7):
            a[r, c] = m[r, c] if r <= c else m[c, r]
    return a


@wp.func
def _eye7_f() -> mat77f:
    v = mat77f()
    for r in range(7):
        for c in range(7):
            v[r, c] = wp.float32(1.0) if r == c else wp.float32(0.0)
    return v


@wp.func
def _jacobi_rot_step(a: mat77f, v: mat77f, p: int, q: int) -> tuple[mat77f, mat77f]:
    apq = a[p, q]
    if wp.abs(apq) <= wp.float32(1.0e-10):
        return a, v
    app = a[p, p]
    aqq = a[q, q]
    tau_j = (aqq - app) / (wp.float32(2.0) * apq)
    if tau_j >= wp.float32(0.0):
        t_j = wp.float32(1.0) / (tau_j + wp.sqrt(wp.float32(1.0) + tau_j * tau_j))
    else:
        t_j = wp.float32(-1.0) / (-tau_j + wp.sqrt(wp.float32(1.0) + tau_j * tau_j))
    c_j = wp.float32(1.0) / wp.sqrt(wp.float32(1.0) + t_j * t_j)
    s_j = t_j * c_j
    a[p, p] = app - t_j * apq
    a[q, q] = aqq + t_j * apq
    a[p, q] = wp.float32(0.0)
    a[q, p] = wp.float32(0.0)
    for r in range(7):
        if r != p and r != q:
            arp = a[r, p]
            arq = a[r, q]
            nrp = c_j * arp - s_j * arq
            nrq = s_j * arp + c_j * arq
            a[r, p] = nrp
            a[p, r] = nrp
            a[r, q] = nrq
            a[q, r] = nrq
    for r in range(7):
        vrp = v[r, p]
        vrq = v[r, q]
        v[r, p] = c_j * vrp - s_j * vrq
        v[r, q] = s_j * vrp + c_j * vrq
    return a, v


@wp.func
def _sym_damping_from_mass(m: mat77f, sqrt_k: wp.array(dtype=wp.float32)) -> mat77f:
    """D(q) = sqrt(M) sqrt(K) + sqrt(K) sqrt(M) via 6-sweep cyclic Jacobi eigendecomposition in float32."""
    a = _sym_init_a(m)
    v = _eye7_f()
    for _sweep in range(6):
        for p in range(7):
            for q in range(p + 1, 7):
                a, v = _jacobi_rot_step(a, v, p, q)

    sw = vec7f()
    for k in range(7):
        ev = a[k, k]
        sw[k] = wp.sqrt(ev) if ev > wp.float32(0.0) else wp.float32(0.0)

    d_mat = mat77f()
    for r in range(7):
        skr = sqrt_k[r]
        for c in range(r, 7):
            sm = wp.float32(0.0)
            for k in range(7):
                sm = sm + v[r, k] * sw[k] * v[c, k]
            val = sm * (skr + sqrt_k[c])
            d_mat[r, c] = val
            d_mat[c, r] = val
    return d_mat


@wp.func
def _accum_gravity_link(
    dg: vec7f,
    orig: mat73f,
    axes: mat73f,
    p: wp.vec3f,
    rot: wp.mat33f,
    gravity: wp.vec3f,
    m_b: wp.float32,
    mc_b: wp.vec3f,
    b: int,
) -> vec7f:
    rot_t = wp.transpose(rot)
    for j in range(b + 1):
        oj = wp.vec3f(orig[j, 0], orig[j, 1], orig[j, 2])
        zj = wp.vec3f(axes[j, 0], axes[j, 1], axes[j, 2])
        lever = wp.cross(zj, p - oj)
        in_link = rot_t * wp.cross(gravity, zj)
        dg[j] = dg[j] - m_b * wp.dot(lever, gravity) - wp.dot(in_link, mc_b)
    return dg


@wp.func
def _accum_mass_link(
    m_mat: mat77f,
    orig: mat73f,
    axes: mat73f,
    p: wp.vec3f,
    rot: wp.mat33f,
    mass_b: wp.float32,
    com_local: wp.vec3f,
    inertia_local: wp.mat33f,
    b: int,
) -> mat77f:
    com_b = p + rot * com_local
    i_w = rot * inertia_local * wp.transpose(rot)
    jv = mat73f()
    iw_z = mat73f()
    for j in range(b + 1):
        oj = wp.vec3f(orig[j, 0], orig[j, 1], orig[j, 2])
        zj = wp.vec3f(axes[j, 0], axes[j, 1], axes[j, 2])
        jv_j = wp.cross(zj, com_b - oj)
        iw_j = i_w * zj
        jv[j, 0] = jv_j[0]
        jv[j, 1] = jv_j[1]
        jv[j, 2] = jv_j[2]
        iw_z[j, 0] = iw_j[0]
        iw_z[j, 1] = iw_j[1]
        iw_z[j, 2] = iw_j[2]
    for j in range(b + 1):
        jv_j = wp.vec3f(jv[j, 0], jv[j, 1], jv[j, 2])
        zj = wp.vec3f(axes[j, 0], axes[j, 1], axes[j, 2])
        for k in range(j, b + 1):
            jv_k = wp.vec3f(jv[k, 0], jv[k, 1], jv[k, 2])
            iw_k = wp.vec3f(iw_z[k, 0], iw_z[k, 1], iw_z[k, 2])
            m_mat[j, k] = m_mat[j, k] + mass_b * wp.dot(jv_j, jv_k) + wp.dot(zj, iw_k)
    return m_mat


@wp.func
def _eval_gravity_chain(
    q: vec7f,
    c_pos: wp.array(dtype=wp.vec3f),
    c_rot: wp.array(dtype=wp.mat33f),
    c_axis: wp.array(dtype=wp.vec3f),
    gravity: wp.vec3f,
    g_vals: wp.array(dtype=wp.float32),
) -> vec7f:
    dg = vec7f()
    orig = mat73f()
    axes = mat73f()
    rot = _eye3_f()
    p = wp.vec3f(0.0, 0.0, 0.0)
    for b in range(7):
        p = p + rot * c_pos[b]
        frame = rot * c_rot[b]
        z_b = frame * c_axis[b]
        orig[b, 0] = p[0]
        orig[b, 1] = p[1]
        orig[b, 2] = p[2]
        axes[b, 0] = z_b[0]
        axes[b, 1] = z_b[1]
        axes[b, 2] = z_b[2]
        rot = frame * _axis_rot_f(c_axis[b], q[b])
        m_b = g_vals[4 * b]
        mc_b = wp.vec3f(g_vals[4 * b + 1], g_vals[4 * b + 2], g_vals[4 * b + 3])
        dg = _accum_gravity_link(dg, orig, axes, p, rot, gravity, m_b, mc_b, b)
    return dg


@wp.func
def _eval_chain(
    q: vec7f,
    c_pos: wp.array(dtype=wp.vec3f),
    c_rot: wp.array(dtype=wp.mat33f),
    c_axis: wp.array(dtype=wp.vec3f),
    c_mass: wp.array(dtype=wp.float32),
    c_com: wp.array(dtype=wp.vec3f),
    c_inertia: wp.array(dtype=wp.mat33f),
    gravity: wp.vec3f,
    g_vals: wp.array(dtype=wp.float32),
    do_grav: int,
    do_mass: int,
) -> tuple[vec7f, mat77f]:
    dg = vec7f()
    m_mat = mat77f()
    orig = mat73f()
    axes = mat73f()
    rot = _eye3_f()
    p = wp.vec3f(0.0, 0.0, 0.0)
    for b in range(7):
        p = p + rot * c_pos[b]
        frame = rot * c_rot[b]
        z_b = frame * c_axis[b]
        orig[b, 0] = p[0]
        orig[b, 1] = p[1]
        orig[b, 2] = p[2]
        axes[b, 0] = z_b[0]
        axes[b, 1] = z_b[1]
        axes[b, 2] = z_b[2]
        rot = frame * _axis_rot_f(c_axis[b], q[b])
        if do_grav != 0:
            m_b = g_vals[4 * b]
            mc_b = wp.vec3f(g_vals[4 * b + 1], g_vals[4 * b + 2], g_vals[4 * b + 3])
            dg = _accum_gravity_link(dg, orig, axes, p, rot, gravity, m_b, mc_b, b)
        if do_mass != 0:
            m_mat = _accum_mass_link(m_mat, orig, axes, p, rot, c_mass[b], c_com[b], c_inertia[b], b)
    return dg, m_mat


@wp.func
def _clamp_f32(x: wp.float32, lo: wp.float32, hi: wp.float32) -> wp.float32:
    """NaN-preserving float32 clamp (Warp wp.clamp maps NaN to hi; this propagates NaN like torch.clamp)."""
    if x != x:
        return x
    return wp.clamp(x, lo, hi)


@wp.func
def _write_impedance_torque(
    env: int,
    q: vec7f,
    qd: vec7f,
    dg: vec7f,
    q_ref: wp.array2d(dtype=wp.float32),
    qd_ref: wp.array2d(dtype=wp.float32),
    kp: wp.array(dtype=wp.float32),
    sqrt_d_scale: wp.array(dtype=wp.float32),
    bias: wp.array(dtype=wp.float32),
    gravity_scale: wp.array(dtype=wp.float32),
    gravity_limit: wp.array(dtype=wp.float32),
    cap: wp.array(dtype=wp.float32),
    d_buf: wp.array3d(dtype=wp.float32),
    tau_buf: wp.array2d(dtype=wp.float32),
    gravity_on: int,
    has_g_limit: int,
):
    dv = vec7f()
    for j in range(7):
        dv[j] = (qd_ref[env, j] - qd[j]) * sqrt_d_scale[j]
    for i in range(7):
        d_term = wp.float32(0.0)
        for j in range(7):
            d_term = d_term + d_buf[env, i, j] * dv[j]
        tau_i = kp[i] * (q_ref[env, i] - q[i]) + d_term * sqrt_d_scale[i] + bias[i]
        if gravity_on != 0:
            dg_f = dg[i]
            if has_g_limit != 0:
                gl = gravity_limit[i]
                dg_f = _clamp_f32(dg_f, -gl, gl)
            tau_i = tau_i - gravity_scale[i] * dg_f
        cp = cap[i]
        tau_buf[env, i] = _clamp_f32(tau_i, -cp, cp)


@wp.kernel
def _command_path_ticks_kernel(
    p_arr: wp.array(dtype=wp.float32),
    v_arr: wp.array(dtype=wp.float32),
    tgt_arr: wp.array(dtype=wp.float32),
    t_start: wp.float64,
    t_active: wp.float64,
    tick64: wp.float64,
    arrival64: wp.float64,
    count: int,
    tick: wp.float32,
    two_acc: wp.float32,
    dv_max: wp.float32,
):
    idx = wp.tid()
    p = p_arr[idx]
    v = v_arr[idx]
    tgt = tgt_arr[idx]
    for k in range(count):
        t64 = t_start + wp.float64(k + 1) * tick64
        left64 = arrival64 - (t64 - t_active)
        if left64 < tick64:
            left64 = tick64
        left = wp.float32(left64)
        d = tgt - p
        stop = wp.sqrt(two_acc * wp.abs(d))
        want = _clamp_f32(d / left, -stop, stop)
        v = v + _clamp_f32(want - v, -dv_max, dv_max)
        p = p + v * tick
    p_arr[idx] = p
    v_arr[idx] = v


@wp.kernel
def _arm_plant_fast_kernel(
    joint_pos: wp.array2d(dtype=wp.float32),
    joint_vel: wp.array2d(dtype=wp.float32),
    joint_ids: wp.array(dtype=wp.int32),
    q_ref: wp.array2d(dtype=wp.float32),
    qd_ref: wp.array2d(dtype=wp.float32),
    c_pos: wp.array(dtype=wp.vec3f),
    c_rot: wp.array(dtype=wp.mat33f),
    c_axis: wp.array(dtype=wp.vec3f),
    gravity: wp.vec3f,
    g_vals: wp.array(dtype=wp.float32),
    kp: wp.array(dtype=wp.float32),
    sqrt_d_scale: wp.array(dtype=wp.float32),
    bias: wp.array(dtype=wp.float32),
    gravity_scale: wp.array(dtype=wp.float32),
    gravity_limit: wp.array(dtype=wp.float32),
    cap: wp.array(dtype=wp.float32),
    d_buf: wp.array3d(dtype=wp.float32),
    tau_buf: wp.array2d(dtype=wp.float32),
    gravity_on: int,
    has_g_limit: int,
):
    """Low-register float32 fast path for the 4/5 substeps that reuse cached D(q)."""
    env = wp.tid()
    q = vec7f()
    qd = vec7f()
    for j in range(7):
        jid = joint_ids[j]
        q[j] = joint_pos[env, jid]
        qd[j] = joint_vel[env, jid]
    dg = vec7f()
    if gravity_on != 0:
        dg = _eval_gravity_chain(q, c_pos, c_rot, c_axis, gravity, g_vals)
    _write_impedance_torque(
        env, q, qd, dg, q_ref, qd_ref, kp, sqrt_d_scale, bias, gravity_scale, gravity_limit, cap, d_buf, tau_buf,
        gravity_on, has_g_limit,
    )


@wp.kernel
def _arm_plant_step_kernel(
    joint_pos: wp.array2d(dtype=wp.float32),
    joint_vel: wp.array2d(dtype=wp.float32),
    joint_ids: wp.array(dtype=wp.int32),
    q_ref: wp.array2d(dtype=wp.float32),
    qd_ref: wp.array2d(dtype=wp.float32),
    c_pos: wp.array(dtype=wp.vec3f),
    c_rot: wp.array(dtype=wp.mat33f),
    c_axis: wp.array(dtype=wp.vec3f),
    c_mass: wp.array(dtype=wp.float32),
    c_com: wp.array(dtype=wp.vec3f),
    c_inertia: wp.array(dtype=wp.mat33f),
    sqrt_k: wp.array(dtype=wp.float32),
    gravity: wp.vec3f,
    g_vals: wp.array(dtype=wp.float32),
    kp: wp.array(dtype=wp.float32),
    sqrt_d_scale: wp.array(dtype=wp.float32),
    bias: wp.array(dtype=wp.float32),
    gravity_scale: wp.array(dtype=wp.float32),
    gravity_limit: wp.array(dtype=wp.float32),
    cap: wp.array(dtype=wp.float32),
    d_buf: wp.array3d(dtype=wp.float32),
    tau_buf: wp.array2d(dtype=wp.float32),
    gravity_on: int,
    has_g_limit: int,
):
    """Full float32 path for the 1/5 substeps that recompute D(q) via 6-sweep Jacobi."""
    env = wp.tid()
    q = vec7f()
    qd = vec7f()
    for j in range(7):
        jid = joint_ids[j]
        q[j] = joint_pos[env, jid]
        qd[j] = joint_vel[env, jid]
    dg, m_mat = _eval_chain(q, c_pos, c_rot, c_axis, c_mass, c_com, c_inertia, gravity, g_vals, gravity_on, 1)
    d_mat = _sym_damping_from_mass(m_mat, sqrt_k)
    for r in range(7):
        for c in range(7):
            d_buf[env, r, c] = d_mat[r, c]
    _write_impedance_torque(
        env, q, qd, dg, q_ref, qd_ref, kp, sqrt_d_scale, bias, gravity_scale, gravity_limit, cap, d_buf, tau_buf,
        gravity_on, has_g_limit,
    )


@wp.kernel
def _arm_damping_subset_kernel(
    joint_pos: wp.array2d(dtype=wp.float32),
    joint_ids: wp.array(dtype=wp.int32),
    env_ids: wp.array(dtype=wp.int64),
    c_pos: wp.array(dtype=wp.vec3f),
    c_rot: wp.array(dtype=wp.mat33f),
    c_axis: wp.array(dtype=wp.vec3f),
    c_mass: wp.array(dtype=wp.float32),
    c_com: wp.array(dtype=wp.vec3f),
    c_inertia: wp.array(dtype=wp.mat33f),
    sqrt_k: wp.array(dtype=wp.float32),
    gravity: wp.vec3f,
    g_vals: wp.array(dtype=wp.float32),
    d_buf: wp.array3d(dtype=wp.float32),
    tau_buf: wp.array2d(dtype=wp.float32),
    recompute_d: int,
):
    """Fused partial-reset kernel: zeroes tau_buf[env] and (when allocated) refreshes D(q) in float32."""
    tid = wp.tid()
    env = int(env_ids[tid])
    if env < 0 or env >= joint_pos.shape[0]:
        return
    for j in range(7):
        tau_buf[env, j] = wp.float32(0.0)
    if recompute_d == 0:
        return
    q = vec7f()
    for j in range(7):
        q[j] = joint_pos[env, joint_ids[j]]
    _dg, m_mat = _eval_chain(q, c_pos, c_rot, c_axis, c_mass, c_com, c_inertia, gravity, g_vals, 0, 1)
    d_mat = _sym_damping_from_mass(m_mat, sqrt_k)
    for r in range(7):
        for c in range(7):
            d_buf[env, r, c] = d_mat[r, c]


_WP_INIT_DONE = False
_STREAM_CACHE: dict[int, object] = {}


def _wp_device(device: torch.device) -> str:
    global _WP_INIT_DONE
    if not _WP_INIT_DONE:
        wp.init()
        _WP_INIT_DONE = True
    return f"cuda:{device.index or 0}"


def _wp_stream(device: torch.device):
    s = torch.cuda.current_stream(device)
    ptr = s.cuda_stream
    ws = _STREAM_CACHE.get(ptr)
    if ws is None:
        ws = wp.stream_from_torch(s)
        _STREAM_CACHE[ptr] = ws
    return ws


def _cached_view(cache: dict, key: str, tensor: torch.Tensor, dtype):
    if not tensor.is_contiguous():
        t = tensor.contiguous()
        return wp.from_torch(t, dtype=dtype), t
    sig = (tensor.data_ptr(), tensor.shape, tensor.device.index)
    hit = cache.get(key)
    if hit is not None and hit[0] == sig:
        return hit[1], tensor
    arr = wp.from_torch(tensor, dtype=dtype)
    cache[key] = (sig, arr)
    return arr, tensor


def make_command_stepper():
    """Return a per-CommandPath CUDA Warp tick stepper with an instance-scoped view cache (no global leaks)."""
    views: dict[str, tuple] = {}

    def _step(
        p: torch.Tensor,
        v: torch.Tensor,
        target: torch.Tensor,
        t_start: float,
        t_active: float,
        count: int,
        tick: float,
        arrival: float,
        acc: float,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        ok_f32 = p.is_cuda and p.dtype == torch.float32 and v.dtype == torch.float32 and target.dtype == torch.float32
        if count <= 0 or not ok_f32:
            return None
        pf = p.view(-1) if p.is_contiguous() else p.contiguous().view(-1)
        vf = v.view(-1) if v.is_contiguous() else v.contiguous().view(-1)
        tf = target.view(-1) if target.is_contiguous() else target.contiguous().view(-1)
        dev = _wp_device(p.device)
        wp_p, _kp = _cached_view(views, "p", pf, wp.float32)
        wp_v, _kv = _cached_view(views, "v", vf, wp.float32)
        wp_t, _kt = _cached_view(views, "t", tf, wp.float32)
        # Compute per-tick remaining time `left` in float64 inside the kernel to match Python CommandPath's tick clock
        # (float32 state parity: < 1e-6 rad on smooth/per-step paths, unbiased long-horizon spread under braking cusps).
        runtime_env.launch(
            _command_path_ticks_kernel,
            dim=pf.numel(),
            inputs=[
                wp_p, wp_v, wp_t,
                float(t_start), float(t_active), float(tick), float(arrival),
                int(count), float(tick), float(2.0 * acc), float(acc * tick),
            ],
            device=dev,
            stream=_wp_stream(p.device),
        )
        return pf.view_as(p), vf.view_as(v)

    return _step


def advance_command_ticks(
    p: torch.Tensor,
    v: torch.Tensor,
    target: torch.Tensor,
    t_start: float,
    t_active: float,
    count: int,
    tick: float,
    arrival: float,
    acc: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Stateless wrapper for direct callers/tests (per-CommandPath users call ``make_command_stepper``)."""
    return make_command_stepper()(p, v, target, t_start, t_active, count, tick, arrival, acc)


class ArmModelWarpCache:
    """Pre-packed float32 Warp views of one arm's static chain + impedance parameters (allocated once per arm)."""

    def __init__(self, model, val: dict, cap: torch.Tensor, gravity_limit: torch.Tensor | None):
        dev = model.pos.device
        self.device = dev
        self.wp_dev = _wp_device(dev)
        self._tensors = [
            model.pos.to(torch.float32).contiguous(),
            model.rot.to(torch.float32).contiguous(),
            model.axis.to(torch.float32).contiguous(),
            model.mass.to(torch.float32).contiguous(),
            model.com.to(torch.float32).contiguous(),
            model.inertia.to(torch.float32).contiguous(),
            model.sqrt_k.to(torch.float32).contiguous(),
            (
                model.gravity_term_values.to(torch.float32).contiguous()
                if model.gravity_term_values is not None
                else torch.zeros(28, dtype=torch.float32, device=dev)
            ),
            val["kp"].to(torch.float32).contiguous(),
            val["sqrt_d_scale"].to(torch.float32).contiguous(),
            val["bias"].to(torch.float32).contiguous(),
            val["gravity_scale"].to(torch.float32).contiguous(),
            (
                gravity_limit.to(torch.float32).contiguous()
                if gravity_limit is not None
                else torch.zeros(7, dtype=torch.float32, device=dev)
            ),
            cap.to(torch.float32).contiguous(),
        ]
        self.c_pos = wp.from_torch(self._tensors[0], dtype=wp.vec3f)
        self.c_rot = wp.from_torch(self._tensors[1], dtype=wp.mat33f)
        self.c_axis = wp.from_torch(self._tensors[2], dtype=wp.vec3f)
        self.c_mass = wp.from_torch(self._tensors[3], dtype=wp.float32)
        self.c_com = wp.from_torch(self._tensors[4], dtype=wp.vec3f)
        self.c_inertia = wp.from_torch(self._tensors[5], dtype=wp.mat33f)
        self.sqrt_k = wp.from_torch(self._tensors[6], dtype=wp.float32)
        g_cpu = model.gravity.detach().cpu().tolist()
        self.gravity = wp.vec3f(float(g_cpu[0]), float(g_cpu[1]), float(g_cpu[2]))
        self.g_vals = wp.from_torch(self._tensors[7], dtype=wp.float32)
        self.kp = wp.from_torch(self._tensors[8], dtype=wp.float32)
        self.sqrt_d_scale = wp.from_torch(self._tensors[9], dtype=wp.float32)
        self.bias = wp.from_torch(self._tensors[10], dtype=wp.float32)
        self.gravity_scale = wp.from_torch(self._tensors[11], dtype=wp.float32)
        self.gravity_limit = wp.from_torch(self._tensors[12], dtype=wp.float32)
        self.cap = wp.from_torch(self._tensors[13], dtype=wp.float32)
        self.has_g_limit = 1 if gravity_limit is not None else 0
        self._views: dict[str, tuple] = {}
        self._reset_checks = 0
        self._dummy_d = wp.from_torch(torch.zeros((1, 7, 7), dtype=torch.float32, device=dev), dtype=wp.float32)

    def _dynamic_views(self, joint_pos, joint_vel, joint_ids_i32, q_ref, qd_ref, d_buf, tau_buf):
        wp_pos, k0 = _cached_view(self._views, "pos", joint_pos, wp.float32)
        wp_vel, k1 = _cached_view(self._views, "vel", joint_vel, wp.float32)
        wp_ids, k2 = _cached_view(self._views, "ids", joint_ids_i32, wp.int32)
        wp_qr, k3 = _cached_view(self._views, "q_ref", q_ref, wp.float32)
        wp_qdr, k4 = _cached_view(self._views, "qd_ref", qd_ref, wp.float32)
        wp_d, k5 = _cached_view(self._views, "d_buf", d_buf, wp.float32)
        wp_tau, k6 = _cached_view(self._views, "tau_buf", tau_buf, wp.float32)
        return (wp_pos, wp_vel, wp_ids, wp_qr, wp_qdr, wp_d, wp_tau), (k0, k1, k2, k3, k4, k5, k6)

    def step(
        self,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
        joint_ids_i32: torch.Tensor,
        q_ref: torch.Tensor,
        qd_ref: torch.Tensor,
        d_buf: torch.Tensor,
        tau_buf: torch.Tensor,
        *,
        recompute_d: bool,
        gravity_on: bool,
    ) -> None:
        (wp_pos, wp_vel, wp_ids, wp_qr, wp_qdr, wp_d, wp_tau), _keep = self._dynamic_views(
            joint_pos, joint_vel, joint_ids_i32, q_ref, qd_ref, d_buf, tau_buf
        )
        g_flag = 1 if gravity_on else 0
        tail = [
            self.gravity, self.g_vals, self.kp, self.sqrt_d_scale, self.bias, self.gravity_scale, self.gravity_limit,
            self.cap, wp_d, wp_tau, g_flag, self.has_g_limit,
        ]
        if not recompute_d:
            inputs = [wp_pos, wp_vel, wp_ids, wp_qr, wp_qdr, self.c_pos, self.c_rot, self.c_axis, *tail]
            kernel = _arm_plant_fast_kernel
        else:
            inputs = [
                wp_pos, wp_vel, wp_ids, wp_qr, wp_qdr, self.c_pos, self.c_rot, self.c_axis,
                self.c_mass, self.c_com, self.c_inertia, self.sqrt_k, *tail,
            ]
            kernel = _arm_plant_step_kernel
        runtime_env.launch(
            kernel, dim=joint_pos.shape[0], inputs=inputs, device=self.wp_dev, stream=_wp_stream(self.device)
        )

    def reset_subset(
        self,
        joint_pos: torch.Tensor,
        joint_ids_i32: torch.Tensor,
        env_ids_i64: torch.Tensor,
        d_buf: torch.Tensor | None,
        tau_buf: torch.Tensor,
    ) -> None:
        wp_pos, _k0 = _cached_view(self._views, "pos", joint_pos, wp.float32)
        wp_ids, _k1 = _cached_view(self._views, "ids", joint_ids_i32, wp.int32)
        wp_tau, _k2 = _cached_view(self._views, "tau_buf", tau_buf, wp.float32)
        if d_buf is not None:
            wp_d, _k3 = _cached_view(self._views, "d_buf", d_buf, wp.float32)
            recompute_d = 1
        else:
            wp_d, _k3, recompute_d = self._dummy_d, None, 0
        env_c = env_ids_i64.contiguous()
        if env_c.numel() > 0:
            if self._reset_checks % 64 == 0:
                if bool(((env_c < 0) | (env_c >= joint_pos.shape[0])).any().item()):
                    raise IndexError(f"reset_subset env_ids out of range [0, {joint_pos.shape[0]})")
            self._reset_checks += 1
        runtime_env.launch(
            _arm_damping_subset_kernel,
            dim=env_c.numel(),
            inputs=[
                wp_pos, wp_ids, wp.from_torch(env_c, dtype=wp.int64),
                self.c_pos, self.c_rot, self.c_axis, self.c_mass, self.c_com, self.c_inertia, self.sqrt_k,
                self.gravity, self.g_vals, wp_d, wp_tau, recompute_d,
            ],
            device=self.wp_dev,
            stream=_wp_stream(self.device),
        )
