"""Net cube rotation about a fixed axis from an evaluate_gmh.py trajectory.

Usage: python rotation_metrics.py TRAJECTORY.npz AX AY AZ
Accumulates the signed rotation about the axis between consecutive steps (until a drop),
then reports turns per episode, seconds per turn and drops. Prints the best episodes.
"""
import sys

import numpy as np

data = np.load(sys.argv[1])
axis = np.array([float(x) for x in sys.argv[2:5]])
axis /= np.linalg.norm(axis)
quat = data["qpos"][:, :, 18:22]  # (T, N, 4) wxyz
quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
valid = data["valid"].astype(bool)
dt = float(data["dt"])


def relative(a, b):
    """Rotation b * a^-1 (wxyz)."""
    w1, x1, y1, z1 = np.moveaxis(b, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(a * np.array([1, -1, -1, -1]), -1, 0)
    return np.stack([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2], -1)


step = relative(quat[:-1], quat[1:])
step *= np.sign(step[..., :1] + 1e-12)
angle = 2 * np.arctan2(np.linalg.norm(step[..., 1:], axis=-1), step[..., 0])
unit = step[..., 1:] / (np.linalg.norm(step[..., 1:], axis=-1, keepdims=True) + 1e-12)
about = angle * (unit @ axis)
alive = valid[1:] & valid[:-1]
net = np.where(alive, about, 0).sum(0)
seconds = alive.sum(0) * dt
dropped = ~valid[-1]
turns = net / (2 * np.pi)
print(f"episodes {len(net)}, {seconds.max():.0f} s each, dropped {dropped.sum()}")
print(f"net turns per episode: median {np.median(turns):.2f}, mean {turns.mean():.2f}, max {turns.max():.2f}")
print(f"episodes with >=1 full turn: {(turns >= 1).sum()}, >=0.5 turn: {(turns >= .5).sum()}")
speed = net / np.maximum(seconds, 1e-6)
print(f"mean rotation speed {np.median(speed):.2f} rad/s (median); seconds per turn "
      f"{2*np.pi/np.median(speed) if np.median(speed) > 0 else float('inf'):.1f}")
order = np.argsort(-net)[:6]
print("best episodes (index, turns, dropped):", [(int(i), round(float(turns[i]), 2), bool(dropped[i])) for i in order])
