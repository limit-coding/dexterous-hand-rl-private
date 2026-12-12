"""Reconstruct 100 ms world-X motion on matched full-minute trajectories from both seeds."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def measure(base, label):
    stem = base.parent / (base.name + '_' + label)
    report = json.loads(stem.with_suffix('.json').read_text())
    with np.load(str(stem) + '_trace.npz') as saved:
        pose, layout = saved['pose'], saved['layout']
        np.testing.assert_array_equal(saved['pose_ticks'], np.arange(1, 3001))
    assert report['steps'] == 3000 and pose.shape[1] == layout.size
    group = {}
    for row, ids in zip(report['rows'], layout):
        assert not any(row['invalid'])
        scores = []
        for j, lane in enumerate(ids):
            quat = np.vstack(([0, 0, 0, 1], pose[:, lane, 3:]))
            drop = row['first_drop_tick'][j]
            # Only complete windows before the first drop are considered live.
            last = drop - 1 if drop > 0 else 3000
            rotation = Rotation.from_quat(quat[:last + 1])
            delta = np.rad2deg((rotation[1:] * rotation[:-1].inv()).as_rotvec()[:, 0])
            angle = np.r_[0., np.cumsum(delta)]
            if row['passed'][j]:
                assert last == 3000 and abs(angle[-1] / 360 - row['turns'][j]) < .003
            increments = np.diff(angle[600::5])
            forward = (increments > 1).sum()
            reverse = (increments < -1).sum()
            still = (abs(increments) <= 1).sum()
            assert forward + reverse + still == len(increments) <= 480
            scores.append([forward, reverse, still, 480-len(increments), int(row['passed'][j]), int(drop>0)])
        group[row['condition']] = np.asarray(scores)
    return report['seed'], group


def analyze(base):
    batches = [measure(base, label) for label in 'AB']
    groups = list(batches[0][1])
    assert groups == list(batches[1][1]) and batches[0][0] != batches[1][0]
    if 'dual_normal' in groups:
        pairs = [('dual_normal', 'normal_only')]
    else:
        variant = 'smooth' if 'pad80_smooth' in groups else 'pace'
        pairs = [(g, g.replace('ordinary', variant)) for g in groups if g.endswith('_ordinary')]
    rng = np.random.default_rng(715932)
    result = {'seeds': [b[0] for b in batches], 'start_s': 12, 'window_s': .1,
              'window_count': 480, 'angle_deadband_deg': 1, 'groups': {}, 'paired': []}
    fields = ['forward','reverse','near_still','unavailable','minute_pass','drop']
    scale = np.array([480,480,480,480,1,1])
    for name in groups:
        records = np.concatenate([b[1][name] for b in batches])
        averaged = (records/scale).mean(0)
        assert np.isclose(averaged[:4].sum(), 1)
        result['groups'][name] = dict(n=len(records), **dict(zip(fields, averaged.tolist())))
    for left, right in pairs:
        effect = [(b[1][right] - b[1][left])/scale for b in batches]
        row = {'left':left,'right':right,'delta':{}}
        for i, key in enumerate(fields):
            samples = [x[:,i] for x in effect]
            draws = sum(rng.choice(s,(10000,len(s))).mean(1) for s in samples)/2
            row['delta'][key] = [float(np.mean(samples)),*np.quantile(draws,[.025,.975]).tolist()]
        result['paired'].append(row)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('base', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    result = analyze(args.base)
    tmp = args.output.with_suffix('.partial')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(args.output)
