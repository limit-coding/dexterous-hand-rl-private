"""Measure how often a held cube moves less than one turn per ten seconds after startup."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def audit(path):
    report = json.loads(path.read_text())
    steps = report['steps']
    assert steps in (3000,9000)
    with np.load(path.with_name(path.stem+'_trace.npz')) as saved:
        pose, layout = saved['pose'], saved['layout']
        np.testing.assert_array_equal(saved['pose_ticks'], np.arange(1,steps+1))
    rows = []
    for row,ids in zip(report['rows'],layout):
        key = row['condition']
        if not (key.endswith('_tuned') or key == 'fixture_scan'):
            continue
        held = ~(np.array(row['drops']) | np.array(row['invalid']))
        passed = np.asarray(row['passed'])
        samples = []
        for trial in np.flatnonzero(held):
            lane = ids[trial]
            q = Rotation.from_quat(np.vstack(([0.,0.,0.,1.],pose[:,lane,3:])))
            turns = (q[1:]*q[:-1].inv()).as_rotvec()[:,0].cumsum()/(2*np.pi)
            total = np.r_[0, turns]
            rolling = total[500:] - total[:-500]
            np.testing.assert_allclose(rolling[-1],row['last10'][trial],atol=.002)
            np.testing.assert_allclose(total[-1],row['turns'][trial],atol=.002)
            # Every complete 10 s window starting at or after the 12 s gate.
            steady = rolling[600:]
            assert len(steady) == steps - 1100 + 1
            samples.append(dict(trial=int(trial),passed=bool(passed[trial]),worst=float(steady.min()),
                                below_one_fraction=float((steady < 1).mean()),median=float(np.median(steady)),
                                final=float(rolling[-1])))
        rows.append(dict(condition=key,starts=report['n'],held_count=len(samples),samples=samples))
    out = path.with_name(path.stem+'_ten_second_margin.json')
    temp = out.with_suffix('.partial')
    temp.write_text(json.dumps(dict(seed=report['seed'],steps=steps,rows=rows),allow_nan=False))
    temp.replace(out)
    print([(r['condition'],r['held_count']) for r in rows],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    audit(p.parse_args().report)
