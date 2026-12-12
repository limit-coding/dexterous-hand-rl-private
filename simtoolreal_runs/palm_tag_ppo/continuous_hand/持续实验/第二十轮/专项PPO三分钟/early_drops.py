"""Independently count first drops before and after the first 4.2 seconds."""
import json
import os
from pathlib import Path
import sys

import numpy as np


def recover(path):
    r = json.loads(path.read_text())
    center = np.asarray(json.loads((Path(os.environ['GMH15_PAD_ASSETS'])/'control.json').read_text())['cube_position'])
    with np.load(path.with_name(path.stem + '_trace.npz')) as saved:
        xyz = saved['pose'][:, :, :3]
        layout = saved['layout']
        np.testing.assert_array_equal(saved['pose_ticks'], np.arange(1, r['steps']+1))
    escaped = (np.linalg.norm(xyz-center, axis=2) > .11) | (xyz[:, :, 2] < .18)
    tick = np.where(escaped.any(0), escaped.argmax(0)+1, -1)
    result = []
    for ids, row in zip(layout, r['rows']):
        t = tick[ids]
        np.testing.assert_array_equal(t > 0, row['drops'])
        result.append(dict(condition=row['condition'], passed=int(sum(row['passed'])),
                           early=int(((t > 0) & (t <= 210)).sum()), late=int((t > 210).sum()),
                           before_first_command=int(((t > 0) & (t <= 30)).sum())))
    out = path.with_name(path.stem + '_early_late.json')
    out.write_text(json.dumps(dict(seed=r['seed'], n=r['n'], rows=result), indent=2))
    print(result)


if __name__ == '__main__':
    recover(Path(sys.argv[1]))
