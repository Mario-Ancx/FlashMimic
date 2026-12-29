"""Pure-Torch quaternion and frame math matching ``flashmimic.engine.mdp`` and ``sim``."""

from __future__ import annotations

import torch


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Conjugate of wxyz quaternion ``(..., 4)``."""
    out = q.clone()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of wxyz quaternions ``a * b``."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert unit wxyz quaternion ``(..., 4)`` to rotation matrix ``(..., 3, 3)``."""
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def quat_to_rot6d(q: torch.Tensor) -> torch.Tensor:
    """First two columns of rotation matrix in row-major order ``(..., 6)`` matching ``mdp.py``."""
    mat = quat_to_rotmat(q)
    return mat[..., :2].reshape(*q.shape[:-1], 6)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector ``v`` by wxyz quaternion ``q``."""
    w = q[..., :1]
    xyz = q[..., 1:]
    t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)
    return v + w * t + torch.linalg.cross(xyz, t, dim=-1)


def quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector ``v`` by inverse (conjugate) of wxyz quaternion ``q``."""
    w = q[..., :1]
    xyz = q[..., 1:]
    t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)
    return v - w * t + torch.linalg.cross(xyz, t, dim=-1)


def yaw_quat(q: torch.Tensor, fraction: float = 1.0) -> torch.Tensor:
    """Extract yaw-only wxyz quaternion scaled by ``fraction`` matching ``mdp.yaw``."""
    w, x, y, z = q.unbind(-1)
    angle = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    half = 0.5 * float(fraction) * angle
    zeros = torch.zeros_like(half)
    return torch.stack((torch.cos(half), zeros, zeros, torch.sin(half)), dim=-1)


def quat_angle_sq(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Squared geodesic rotation angle between wxyz quaternions ``a`` and ``b``."""
    # a * b^{-1}
    u, v = a[..., 1:], b[..., 1:]
    xyz = a[..., :1] * (-v) + b[..., :1] * u + torch.linalg.cross(u, -v, dim=-1)
    w = (a * b).sum(dim=-1).abs().clamp_max(1.0)
    ang = 2.0 * torch.atan2(xyz.norm(dim=-1), w)
    return ang * ang


def quat_from_euler_xyz(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Convert XYZ Euler angles (radians) to wxyz quaternion matching ``wp.quat_rpy``."""
    cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
    cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
    cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
    return torch.stack(
        (
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ),
        dim=-1,
    )
