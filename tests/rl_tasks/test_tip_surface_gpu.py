"""CPU Warp kernel parity & NaN/guard tests for ``dexengine.rl.tasks.mdp.tip_surface_gpu``."""

from __future__ import annotations

import math

import pytest
import torch

from dexengine.rl.tasks.mdp import tip_surface_gpu as TSG
from dexengine.rl.tasks.mdp.artic_parts import SurfaceParts


def _sphere_points(p: int = 128, radius: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(7)
    nrm = torch.randn(p, 3, generator=g)
    nrm = nrm / nrm.norm(dim=-1, keepdim=True)
    return nrm * radius, nrm


def _rand_quats(n: int, seed: int = 11) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, 4, generator=g)
    return q / q.norm(dim=-1, keepdim=True)


def _run_rigid_kernel(kind: str, tips, obj_pos, obj_quat, pts, nrm, clip_ids=None, want_nrm: int = 1):
    k = TSG._get_kernels()
    wp = k["wp"]
    n_env, n_tips = tips.shape[:2]
    p_len = int(pts.shape[0] if kind == "shared" else pts.shape[1])
    out_d = torch.empty((n_env, n_tips), dtype=torch.float32)
    out_v = torch.empty((n_env, n_tips, 3), dtype=torch.float32)
    out_n = torch.empty((n_env, n_tips, 3), dtype=torch.float32)
    inputs = [
        wp.from_torch(tips.contiguous(), dtype=wp.vec3),
        wp.from_torch(obj_pos.contiguous(), dtype=wp.vec3),
        wp.from_torch(obj_quat.contiguous(), dtype=wp.vec4),
        wp.from_torch(pts.contiguous(), dtype=wp.vec3),
        wp.from_torch(nrm.contiguous(), dtype=wp.vec3),
    ]
    if kind == "indexed":
        assert clip_ids is not None
        inputs.append(wp.from_torch(clip_ids.to(torch.int32).contiguous(), dtype=wp.int32))
    inputs.extend([p_len, want_nrm])
    wp.launch(
        k[kind],
        dim=(n_env, n_tips),
        inputs=inputs,
        outputs=[wp.from_torch(out_d), wp.from_torch(out_v, dtype=wp.vec3), wp.from_torch(out_n, dtype=wp.vec3)],
        device="cpu",
    )
    return out_d, out_v, out_n


def test_rigid_kernels_match_reference_and_propagate_nan():
    """Shared, batched, and indexed Warp kernels agree with _cpu_fallback and output NaN on non-finite inputs."""
    pts0, nrm0 = _sphere_points(128)
    pts1, nrm1 = _sphere_points(128, radius=0.08)
    n_env, n_tips = 4, 5
    g = torch.Generator().manual_seed(19)
    obj_pos = torch.randn(n_env, 3, generator=g) * 0.5
    obj_quat = _rand_quats(n_env)
    tips = obj_pos.unsqueeze(1) + torch.randn(n_env, n_tips, 3, generator=g) * 0.08
    # Inject NaN in tip[1, 2] and object pos[3].
    tips_nan = tips.clone()
    tips_nan[1, 2, 0] = math.nan
    pos_nan = obj_pos.clone()
    pos_nan[3, 1] = math.nan

    d_ref, v_ref, n_ref = TSG._cpu_fallback(tips, obj_pos, obj_quat, pts0, nrm0)
    d_s, v_s, n_s = _run_rigid_kernel("shared", tips, obj_pos, obj_quat, pts0, nrm0)
    assert (d_s - d_ref).abs().max().item() < 1e-4
    assert (v_s - v_ref).abs().max().item() < 5e-3
    assert (n_s - n_ref).abs().max().item() < 0.1

    pts_b = torch.stack([pts0, pts1, pts0, pts1])
    nrm_b = torch.stack([nrm0, nrm1, nrm0, nrm1])
    pts_c = torch.stack([pts0, pts1])
    nrm_c = torch.stack([nrm0, nrm1])
    cids = torch.tensor([0, 1, 0, 1], dtype=torch.long)

    d_b, _, _ = _run_rigid_kernel("batched", tips, obj_pos, obj_quat, pts_b, nrm_b)
    d_i, _, _ = _run_rigid_kernel("indexed", tips, obj_pos, obj_quat, pts_c, nrm_c, clip_ids=cids)
    assert torch.allclose(d_b, d_i, atol=1e-6)

    for kind, p_arg, n_arg, cid_arg in (
        ("shared", pts0, nrm0, None),
        ("batched", pts_b, nrm_b, None),
        ("indexed", pts_c, nrm_c, cids),
    ):
        dn, vn, nn = _run_rigid_kernel(kind, tips_nan, pos_nan, obj_quat, p_arg, n_arg, clip_ids=cid_arg)
        assert torch.isnan(dn[1, 2]) and torch.isnan(vn[1, 2]).all() and torch.isnan(nn[1, 2]).all()
        assert torch.isnan(dn[3]).all() and torch.isnan(vn[3]).all()
        assert torch.isfinite(dn[0]).all() and torch.isfinite(dn[2]).all()


def _run_artic_kernel(tips, obj_pos, obj_quat, pts_c, nrm_c, sp, theta, cids):
    k = TSG._get_kernels()
    wp = k["wp"]
    out_d = torch.empty(tips.shape[:2], dtype=torch.float32)
    out_v = torch.empty((*tips.shape[:2], 3), dtype=torch.float32)
    out_n = torch.empty((*tips.shape[:2], 3), dtype=torch.float32)
    wp.launch(
        k["artic"],
        dim=tips.shape[:2],
        inputs=[
            wp.from_torch(tips.contiguous(), dtype=wp.vec3),
            wp.from_torch(obj_pos.contiguous(), dtype=wp.vec3),
            wp.from_torch(obj_quat.contiguous(), dtype=wp.vec4),
            wp.from_torch(pts_c.contiguous(), dtype=wp.vec3),
            wp.from_torch(nrm_c.contiguous(), dtype=wp.vec3),
            wp.from_torch(sp.moving.to(torch.int32).contiguous(), dtype=wp.int32),
            wp.from_torch(sp.axis.contiguous(), dtype=wp.vec3),
            wp.from_torch(sp.anchor.contiguous(), dtype=wp.vec3),
            wp.from_torch(sp.theta0.contiguous(), dtype=wp.float32),
            wp.from_torch(sp.slide.to(torch.int32).contiguous(), dtype=wp.int32),
            wp.from_torch(theta.contiguous(), dtype=wp.float32),
            wp.from_torch(cids.to(torch.int32).contiguous(), dtype=wp.int32),
            int(pts_c.shape[1]),
            1,
        ],
        outputs=[wp.from_torch(out_d), wp.from_torch(out_v, dtype=wp.vec3), wp.from_torch(out_n, dtype=wp.vec3)],
        device="cpu",
    )
    return out_d, out_v, out_n


def test_artic_kernel_matches_surface_parts_pose_propagates_nan_and_guards_rows():
    """Articulated kernel matches SurfaceParts.pose for revolute & slide, propagates NaN theta/tip, and guards rows."""
    pts0, nrm0 = _sphere_points(64)
    pts_c = torch.stack([pts0, pts0 * 1.2])
    nrm_c = torch.stack([nrm0, nrm0])
    moving = torch.zeros(2, 64, dtype=torch.bool)
    moving[:, 32:] = True
    sp = SurfaceParts(
        moving=moving,
        axis=torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
        anchor=torch.tensor([[0.01, -0.02, 0.0], [0.0, 0.0, 0.0]]),
        theta0=torch.tensor([0.1, 0.0]),
        slide=torch.tensor([False, True]),
    )
    cids = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    theta = torch.tensor([0.5, 0.04, -0.3, 0.02], dtype=torch.float32)
    obj_pos = torch.zeros(4, 3)
    obj_quat = _rand_quats(4, seed=23)
    tips = torch.randn(4, 5, 3, generator=torch.Generator().manual_seed(29)) * 0.08

    d_ref, _, _ = TSG.nearest_surface_artic(tips, obj_pos, obj_quat, pts_c, nrm_c, sp, theta, clip_ids=cids)
    out_d, _, _ = _run_artic_kernel(tips, obj_pos, obj_quat, pts_c, nrm_c, sp, theta, cids)
    assert (out_d - d_ref).abs().max().item() < 1e-4

    # NaN theta must yield NaN distance (even on static-part tips) and NaN tip must yield NaN.
    theta_nan = theta.clone()
    theta_nan[2] = math.nan
    tips_nan = tips.clone()
    tips_nan[0, 1, 2] = math.nan
    out_d, out_v, _ = _run_artic_kernel(tips_nan, obj_pos, obj_quat, pts_c, nrm_c, sp, theta_nan, cids)
    assert torch.isnan(out_d[0, 1]) and torch.isnan(out_v[0, 1]).all()
    assert torch.isnan(out_d[2]).all() and torch.isnan(out_v[2]).all()
    assert torch.isfinite(out_d[1]).all() and torch.isfinite(out_d[3]).all()

    # Multi-row SurfaceParts with clip_ids=None must raise on both CPU and GPU paths.
    with pytest.raises(ValueError, match="no clip ids"):
        sp.rows(None, 4)
