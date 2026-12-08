"""Pure-torch math for the GMH15 cube task (no Isaac Gym import, unit-testable).

Quaternions use the Isaac Gym (x, y, z, w) layout.
"""
import json
import math
import os
from pathlib import Path

import torch


def interpolate_joint_path(closure, path_s, path_joints):
    index = torch.searchsorted(path_s, closure.contiguous()).clamp(1, len(path_s) - 1)
    fraction = (closure - path_s[index - 1]) / (path_s[index] - path_s[index - 1])
    start = path_joints[index - 1]
    return start + fraction[..., None] * (path_joints[index] - start)


def load_index_calibration(path_s, path_joints):
    filename = os.environ.get("GMH15_INDEX_CALIBRATION")
    if not filename:
        return None
    profile = json.loads(Path(filename).read_text())
    corrections = path_s.new_tensor(profile["index_mcp"]["correction_counts_degrees"])
    if corrections.ndim != 2 or corrections.shape[1] != 2 or corrections.shape[0] < 3:
        raise ValueError("Index calibration must contain at least three count/degree pairs")
    knots = (corrections[:, 0] / 10_000).contiguous()
    delta = torch.deg2rad(corrections[:, 1:2])
    if (not torch.isfinite(corrections).all() or not (knots.diff() > 0).all()
            or knots[0] < path_s[0] or knots[-1] > path_s[-1]
            or delta[0, 0] != 0 or delta[-1, 0] != 0):
        raise ValueError("Index calibration needs ordered in-range counts and zero endpoint corrections")
    calibrated_s = torch.cat((path_s, knots)).unique(sorted=True)
    calibrated_angles = interpolate_joint_path(calibrated_s, path_s, path_joints)
    supported = (calibrated_s >= knots[0]) & (calibrated_s <= knots[-1])
    calibrated_angles[supported, :1] += interpolate_joint_path(calibrated_s[supported], knots, delta)
    if (calibrated_angles[supported, 0].diff() < 0).any():
        raise ValueError("Index calibration makes MCP angle decrease as the motor closes")
    return calibrated_s, calibrated_angles


def quat_conjugate(q):
    return torch.cat((-q[..., :3], q[..., 3:]), dim=-1)


def quat_multiply(a, b):
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack((
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
        aw*bw - ax*bx - ay*by - az*bz,
    ), dim=-1)


def axis_angle_quat(axis, angle):
    """Unit axis (N, 3) and angle in radians (scalar or (N,))."""
    angle = torch.as_tensor(angle, dtype=axis.dtype, device=axis.device)
    half = (angle / 2).expand(axis.shape[:-1]).unsqueeze(-1)
    return torch.cat((axis * torch.sin(half), torch.cos(half)), dim=-1)


def geodesic_angle(q, goal):
    """Rotation angle between two orientations, in [0, pi]; sign-invariant."""
    dot = (q * goal).sum(-1).abs().clamp(0, 1)
    return 2 * torch.acos(dot)


def chordal_error(q, goal):
    """2 sin(theta/2): smooth everywhere (unlike acos near 0), monotone in theta.

    Proportional to the Frobenius distance between rotation matrices.
    """
    dot = (q * goal).sum(-1).abs().clamp(0, 1)
    return 2 * torch.sqrt((1 - dot.square()).clamp_min(0))


def signed_rotation_about(q_prev, q, axis):
    """World-frame incremental rotation q * q_prev^-1 projected on axis (radians)."""
    delta = quat_multiply(q, quat_conjugate(q_prev))
    delta = torch.where(delta[..., 3:] < 0, -delta, delta)
    sin_half = delta[..., :3].norm(dim=-1)
    angle = 2 * torch.atan2(sin_half, delta[..., 3])
    direction = delta[..., :3] / sin_half.clamp_min(1e-9).unsqueeze(-1)
    return angle * (direction * axis).sum(-1)


def validate_goal_tolerances(target_degrees, *tolerance_degrees):
    """Reject configurations where an unmoved cube already counts as success.

    The first goal is target_degrees away from the start, so any tolerance at
    or above that admits a zero-motion success. Requiring half the magnitude
    leaves the policy at least target/2 of real rotation per goal.
    """
    worst = max(tolerance_degrees)
    if worst > target_degrees / 2:
        raise ValueError(
            f"success tolerance {worst} deg exceeds half the goal magnitude "
            f"{target_degrees} deg; a stationary cube would be scored as success")


DENSE_DEFAULTS = {
    "rotDenseScale": 0.1,      # per step * 1/(theta + rotEps)
    "rotEps": 0.1,             # rad
    "rotProgressScale": 20.0,  # * decrease of chordal error, signed (retreat costs, recovery pays)
    "successBonus": 250.0,
    "dropPenalty": 100.0,
    "positionFreeRadius": 0.01,  # m, translation allowed for regrasping
    "positionScale": 20.0,       # per step * metres beyond free radius
    "actionRateScale": 0.01,
    "jointVelocityScale": 0.0005,
}


def dense_reward_terms(angle, chord, prev_chord, distance, reached, drop,
                       action, prev_action, joint_velocity, weights):
    """Separately computed reward components, each (N,). Sum gives the reward."""
    w = weights
    return {
        "rot_dense": w["rotDenseScale"] / (angle + w["rotEps"]),
        "rot_progress": w["rotProgressScale"] * (prev_chord - chord),
        "success": w["successBonus"] * reached.float(),
        "drop": -w["dropPenalty"] * drop.float(),
        "position": -w["positionScale"] * (distance - w["positionFreeRadius"]).clamp_min(0),
        "action_rate": -w["actionRateScale"] * (action - prev_action).square().sum(-1),
        "joint_velocity": -w["jointVelocityScale"] * joint_velocity.square().sum(-1),
    }
