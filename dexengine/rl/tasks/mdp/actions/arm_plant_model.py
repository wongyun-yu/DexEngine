"""Rigid-body model of one 7-joint arm in torch, batched over environments (no simulator, no Isaac import).

The identified arm plant (``arm_plant.py``) needs, at the simulated posture, what the real robot's controller computes
from its own description: the joint inertia matrix M(q) of the arm, the damping matrix
D(q) = sqrt(M) sqrt(K) + sqrt(K) sqrt(M), and a gravity torque dg(q) from point masses on the arm links. PhysX's own
generalised mass matrix is the simulated body's, not the robot's description (it follows the hand that is built into the
USD and leaves joint armature out), so the chain is given as data, in the plant's config file.

Chain data: for joint i = 0..6 the child frame in its parent (``pos``, ``rot``), the joint axis in the child frame and
the child's inertial values (``mass``, ``com``, ``inertia`` about the centre of mass, in the child frame). Everything is
expressed in the frame of the arm's base, the parent of joint 0; ``gravity`` is given in that frame.
"""

from __future__ import annotations

import torch

from dexengine.rl.tasks.mdp.actions.arm_command_path import N_JOINTS


def _axis_rotation(axis: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Rotation by ``q`` (N,) about the unit ``axis`` (3,): (N, 3, 3)."""
    x, y, z = axis
    zero = torch.zeros((), dtype=q.dtype, device=q.device)
    k = torch.stack([torch.stack([zero, -z, y]), torch.stack([z, zero, -x]), torch.stack([-y, x, zero])])
    s, c = torch.sin(q)[:, None, None], torch.cos(q)[:, None, None]
    return torch.eye(3, dtype=q.dtype, device=q.device)[None] + s * k[None] + (1 - c) * (k @ k)[None]


class ArmModel:
    """One arm of the robot's own description. All methods take ``q`` (N, 7) and return double-precision tensors."""

    def __init__(self, chain: dict, stiffness, gravity, gravity_term=None, device="cpu"):
        def t(x):
            return torch.as_tensor(x, dtype=torch.float64, device=device)

        self.pos, self.rot, self.axis = t(chain["pos"]), t(chain["rot"]), t(chain["axis"])
        self.mass, self.com, self.inertia = t(chain["mass"]), t(chain["com"]), t(chain["inertia"])
        shapes = (self.pos.shape, self.rot.shape, self.inertia.shape)
        if shapes != ((N_JOINTS, 3), (N_JOINTS, 3, 3), (N_JOINTS, 3, 3)):
            raise ValueError(f"ArmModel: a chain of {N_JOINTS} joints is expected, got pos {tuple(self.pos.shape)}")
        self.sqrt_k = torch.sqrt(t(stiffness))
        self.gravity = t(gravity)
        self.gravity_term_values = None if gravity_term is None else t(gravity_term)
        if self.gravity_term_values is not None and self.gravity_term_values.shape != (4 * N_JOINTS,):
            raise ValueError("ArmModel: the gravity term holds [m, m*cx, m*cy, m*cz] per link (28 values)")

    def kinematics(self, q: torch.Tensor):
        """Joint origins (N, 7, 3), joint axes (N, 7, 3) and link rotations (N, 7, 3, 3) in the base frame."""
        q = q.to(torch.float64)
        n = q.shape[0]
        rot = torch.eye(3, dtype=torch.float64, device=q.device)[None].repeat(n, 1, 1)
        p = torch.zeros(n, 3, dtype=torch.float64, device=q.device)
        origins, axes, rots = [], [], []
        for i in range(N_JOINTS):
            p = p + rot @ self.pos[i]
            frame = rot @ self.rot[i]
            origins.append(p)
            axes.append(frame @ self.axis[i])
            rot = frame @ _axis_rotation(self.axis[i], q[:, i])
            rots.append(rot)
        return torch.stack(origins, 1), torch.stack(axes, 1), torch.stack(rots, 1)

    def mass_matrix(self, q: torch.Tensor) -> torch.Tensor:
        """Joint inertia matrix of the arm, (N, 7, 7): link inertia only, as the robot's controller builds it."""
        origins, axes, rots = self.kinematics(q)
        n = origins.shape[0]
        out = torch.zeros(n, N_JOINTS, N_JOINTS, dtype=torch.float64, device=origins.device)
        for b in range(N_JOINTS):
            com = origins[:, b] + rots[:, b] @ self.com[b]
            jv = torch.zeros(n, 3, N_JOINTS, dtype=torch.float64, device=origins.device)
            jw = torch.zeros_like(jv)
            arm = com[:, None, :] - origins[:, : b + 1]
            jv[:, :, : b + 1] = torch.linalg.cross(axes[:, : b + 1], arm).transpose(1, 2)
            jw[:, :, : b + 1] = axes[:, : b + 1].transpose(1, 2)
            inertia_w = rots[:, b] @ self.inertia[b] @ rots[:, b].transpose(1, 2)
            out = out + self.mass[b] * jv.transpose(1, 2) @ jv + jw.transpose(1, 2) @ inertia_w @ jw
        return out

    def damping(self, q: torch.Tensor) -> torch.Tensor:
        """D(q) = sqrt(M) sqrt(K) + sqrt(K) sqrt(M), (N, 7, 7), the matrix square root taken of the symmetric M."""
        w, v = torch.linalg.eigh(self.mass_matrix(q))
        sqrt_m = (v * torch.sqrt(torch.clamp(w, min=0.0))[:, None, :]) @ v.transpose(1, 2)
        return sqrt_m * self.sqrt_k[None, None, :] + self.sqrt_k[None, :, None] * sqrt_m

    def gravity_term(self, q: torch.Tensor) -> torch.Tensor:
        """Gravity torque of the point masses [m, m*c] on the links, (N, 7): what the robot's gravity model lacks."""
        if self.gravity_term_values is None:
            raise ValueError("ArmModel: no gravity term values were given")
        origins, axes, rots = self.kinematics(q)
        n = origins.shape[0]
        g = self.gravity.to(origins.device)
        g_cross_z = torch.linalg.cross(g[None, None, :].expand(n, N_JOINTS, 3), axes)
        out = torch.zeros(n, N_JOINTS, dtype=torch.float64, device=origins.device)
        for b in range(N_JOINTS):
            m, mc = self.gravity_term_values[4 * b], self.gravity_term_values[4 * b + 1 : 4 * b + 4]
            lever = torch.linalg.cross(axes[:, : b + 1], origins[:, b : b + 1] - origins[:, : b + 1])
            in_link = torch.einsum("nik,nji->njk", rots[:, b], g_cross_z[:, : b + 1])  # R_b^T (g x z_j)
            out[:, : b + 1] = out[:, : b + 1] - m * (lever @ g) - in_link @ mc
        return out
