from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation

here = Path(__file__).resolve().parent
parts = json.loads((here / 'palm_fixed_planes12.json').read_text())['parts']
assert [p['name'] for p in parts] == ['right_palm_link', 'right_index_camera_link_0']

def signal(pose, ticks):
    q = Rotation.from_quat(pose[:, 3:])
    increments = np.rad2deg((q[1:] * q[:-1].inv()).as_rotvec()[:, 0])
    degrees = np.r_[0., increments.cumsum()]
    advance = degrees[ticks] - degrees[ticks - 25]
    rotation = q[ticks].as_matrix()
    bounds = []
    for part in parts:
        normal = np.asarray(part['normals'])
        radius = .027 * abs(normal @ rotation).sum(axis=2)
        bounds.append((pose[ticks, :3] @ normal.T - part['support'] - radius).max(axis=1))
    gap = np.minimum(*bounds)
    return .20 * np.clip(1 - gap / .003, 0, 1) * np.clip(1 - advance / 4, 0, 1)


