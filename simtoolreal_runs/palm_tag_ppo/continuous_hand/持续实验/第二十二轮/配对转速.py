"""Compare rate and reverse motion on exactly matched starts that meet the first 12 s gate."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def analyze(path):
    report = json.loads(path.read_text())
    gates = json.loads(path.with_name(path.stem+'_gates.json').read_text())
    assert gates['seed'] == report['seed'] and report['steps'] == 3000
    conditions = ['pad8_tuned','pad3_tuned']
    with np.load(path.with_name(path.stem+'_trace.npz')) as saved:
        np.testing.assert_array_equal(saved['pose_ticks'], np.arange(1,3001))
        pose, layout = saved['pose'], saved['layout']
    keep = np.ones(report['n'],bool)
    groups = []
    for condition in conditions:
        index = next(i for i,r in enumerate(report['rows']) if r['condition'] == condition)
        row, gate = report['rows'][index], gates['rows'][index]
        assert gate['condition'] == condition
        keep &= (np.array(gate['first_slow_end_tick'])>600) & (np.array(gate['first_drop_tick'])>3000)
        keep &= ~np.asarray(row['invalid'])
        groups.append((condition,row,layout[index]))
    ids = np.flatnonzero(keep)
    results = {}
    for condition,row,lanes in groups:
        rates = []
        for i in ids:
            xyzq = pose[:,lanes[i]]
            q = Rotation.from_quat(np.vstack(([0.,0.,0.,1.],xyzq[:,3:])))
            axis = np.rad2deg((q[1:]*q[:-1].inv()).as_rotvec()[:,0])
            np.testing.assert_allclose(axis.sum()/360,row['turns'][i],atol=.002)
            bins = []
            for lo,hi in [(0,12),(12,36),(36,60)]:
                delta = axis[lo*50:hi*50].reshape(-1,5).sum(1)
                bins.append(dict(net_rpm=float(delta.sum()/6/(hi-lo)),
                                 forward_rpm=float(delta.clip(min=0).sum()/6/(hi-lo)),
                                 reverse_rpm=float(-delta.clip(max=0).sum()/6/(hi-lo))))
            rates.append(bins)
        results[condition] = rates
    result = dict(seed=report['seed'], starts=report['n'], trials=ids.tolist(),
                  periods=[[0,12],[12,36],[36,60]], rows=results)
    out = path.with_name(path.stem+'_paired_speed.json')
    temp = out.with_suffix('.partial')
    temp.write_text(json.dumps(result,indent=2,allow_nan=False))
    temp.replace(out)
    print(report['seed'],len(ids),flush=True)


if __name__=='__main__':
    analyze(Path(sys.argv[1]))
