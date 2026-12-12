"""Batched rotation utilities (wxyz quaternions, row-major 3x3 matrices)."""

import torch
import torch.nn.functional as F


def quat_to_mat(q):
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(*q.shape[:-1], 3, 3)


def mat_to_quat(R):
    m = R
    t = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    qw = torch.sqrt((1 + t).clamp_min(1e-12)) / 2
    qx = torch.sqrt((1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2]).clamp_min(1e-12)) / 2
    qy = torch.sqrt((1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2]).clamp_min(1e-12)) / 2
    qz = torch.sqrt((1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]).clamp_min(1e-12)) / 2
    qx = torch.copysign(qx, m[..., 2, 1] - m[..., 1, 2])
    qy = torch.copysign(qy, m[..., 0, 2] - m[..., 2, 0])
    qz = torch.copysign(qz, m[..., 1, 0] - m[..., 0, 1])
    return F.normalize(torch.stack((qw, qx, qy, qz), -1), dim=-1)


def mm(a, b):
    return a @ b


def mv(R, v):
    return (R @ v.unsqueeze(-1)).squeeze(-1)


def skew(v):
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(*v.shape[:-1], 3, 3)


def so3_exp(v):
    theta2 = (v * v).sum(-1, keepdim=True).unsqueeze(-1)
    theta = torch.sqrt(theta2.clamp_min(1e-12))
    K = skew(v)
    small = theta2 < 1e-8
    a = torch.where(small, 1 - theta2 / 6, torch.sin(theta) / theta)
    b = torch.where(small, 0.5 - theta2 / 24, (1 - torch.cos(theta)) / theta2.clamp_min(1e-12))
    eye = torch.eye(3, device=v.device, dtype=v.dtype).expand(K.shape)
    return eye + a * K + b * (K @ K)


def so3_log(R):
    """Rotation vector of R; uses atan2 for well-behaved gradients near identity."""
    vee = 0.5 * torch.stack(
        (R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]), -1
    )
    s = vee.norm(dim=-1, keepdim=True)
    c = ((R.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) - 1) * 0.5).clamp(-1, 1)
    theta = torch.atan2(s, c)
    scale = torch.where(s < 1e-6, 1 + theta * theta / 6, theta / s.clamp_min(1e-12))
    return vee * scale


def rot_angle(Ra, Rb):
    """Geodesic angle between rotation matrices (radians), differentiable."""
    rel = Ra.transpose(-1, -2) @ Rb
    vee = 0.5 * torch.stack(
        (rel[..., 2, 1] - rel[..., 1, 2], rel[..., 0, 2] - rel[..., 2, 0], rel[..., 1, 0] - rel[..., 0, 1]), -1
    )
    s = torch.sqrt((vee * vee).sum(-1) + 1e-12)
    c = ((rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * 0.5).clamp(-1, 1)
    return torch.atan2(s, c)


def orthonormalize(R):
    """Project a near-rotation (e.g. a network-integrated matrix) back onto SO(3)."""
    a, b = R[..., :, 0], R[..., :, 1]
    x = F.normalize(a, dim=-1)
    y = F.normalize(b - (x * b).sum(-1, keepdim=True) * x, dim=-1)
    z = torch.cross(x, y, dim=-1)
    return torch.stack((x, y, z), -1)
