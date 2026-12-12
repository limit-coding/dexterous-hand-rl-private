"""Postprocess recorded positions for PPO reward construction, outside the actor."""
import sys
from pathlib import Path

import numpy as np
from support_geometry import PadGeometry


def label(source, dest):
    geom = PadGeometry()
    with np.load(source) as saved:
        poses, joints, valid = (saved[k] for k in ('poses', 'joints', 'valid'))
    assert valid.shape == poses.shape[:2] == joints.shape[:2] and len(valid) == 20
    labels = np.zeros(valid.shape, dtype=bool)
    for t, i in np.argwhere(valid):
        labels[t, i] = geom.supported(poses[t, i], joints[t, i])
    np.save(dest, labels)


if __name__ == '__main__':
    label(Path(sys.argv[1]), Path(sys.argv[2]))
