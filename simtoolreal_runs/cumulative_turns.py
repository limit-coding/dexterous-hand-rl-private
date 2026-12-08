"""Per-step cumulative signed rotation (degrees) about a fixed axis for one episode.

Usage: python cumulative_turns.py TRAJECTORY.npz ENV AX AY AZ STRIDE OUTPUT.npy
Same accumulation as rotation_metrics.py; samples every STRIDE-th step to match rendered frames.
"""
import sys

import numpy as np

path, env, ax, ay, az, stride, output = sys.argv[1:8]
axis = np.array([float(ax), float(ay), float(az)])
axis /= np.linalg.norm(axis)
data = np.load(path)
quat = data["qpos"][:, int(env), 18:22]
quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
valid = data["valid"][:, int(env)].astype(bool)
a, b = quat[:-1] * np.array([1, -1, -1, -1]), quat[1:]
w1, x1, y1, z1 = b.T
w2, x2, y2, z2 = a.T
step = np.stack([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                 w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2], -1)
step *= np.sign(step[:, :1] + 1e-12)
angle = 2 * np.arctan2(np.linalg.norm(step[:, 1:], axis=-1), step[:, 0])
unit = step[:, 1:] / (np.linalg.norm(step[:, 1:], axis=-1, keepdims=True) + 1e-12)
about = np.where(valid[1:] & valid[:-1], angle * (unit @ axis), 0)
total = np.degrees(np.concatenate([[0], np.cumsum(about)]))
np.save(output, total[::int(stride)])
print("final", total[-1] / 360, "turns")
