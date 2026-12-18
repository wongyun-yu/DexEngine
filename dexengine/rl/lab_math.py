"""WXYZ math for DexEngine. Never change quaternion convention inside policies or replay."""

from __future__ import annotations

from dexengine.rl.lab_api import LAB3, from_lab, to_lab


def __getattr__(name):
    # Preserve the native 2.x functions and convention-neutral helpers.
    if LAB3 and name not in {"convert_quat", "matrix_from_euler"}:
        raise AttributeError(f"Review the quaternion order for {name}")
    from isaaclab.utils import math

    return getattr(math, name)


if LAB3:
    import torch

    import isaaclab.utils.math as _math

    def quat_apply(quat, vec):
        xyz = quat[..., 1:]
        cross = 2 * torch.linalg.cross(xyz, vec)
        return vec + quat[..., :1] * cross + torch.linalg.cross(xyz, cross)

    def quat_apply_inverse(quat, vec):
        xyz = quat[..., 1:]
        cross = 2 * torch.linalg.cross(xyz, vec)
        return vec - quat[..., :1] * cross + torch.linalg.cross(xyz, cross)

    def quat_conjugate(q):
        return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)

    def quat_mul(q1, q2):
        a, b = q1[..., :1], q2[..., :1]
        x, y = q1[..., 1:], q2[..., 1:]
        return torch.cat((a * b - (x * y).sum(-1, keepdim=True), a * y + b * x + torch.linalg.cross(x, y)), -1)

    def quat_inv(q, eps=1.0e-9):
        return from_lab(_math.quat_inv(to_lab(q), eps))

    def matrix_from_quat(quaternions):
        return _math.matrix_from_quat(to_lab(quaternions))

    def quat_from_matrix(matrix):
        return from_lab(_math.quat_from_matrix(matrix))

    def axis_angle_from_quat(quat, eps=1.0e-6):
        return _math.axis_angle_from_quat(to_lab(quat), eps)

    def quat_from_angle_axis(angle, axis):
        return from_lab(_math.quat_from_angle_axis(angle, axis))

    def quat_error_magnitude(q1, q2):
        return _math.quat_error_magnitude(to_lab(q1), to_lab(q2))

    def subtract_frame_transforms(t01, q01, t02, q02):
        p, q = _math.subtract_frame_transforms(t01, to_lab(q01), t02, to_lab(q02))
        return p, from_lab(q)
