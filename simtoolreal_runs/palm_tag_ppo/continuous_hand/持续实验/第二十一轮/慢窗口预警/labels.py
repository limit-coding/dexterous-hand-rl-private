"""Use future cube rotation to label each decision, never forwarding pose to the actor."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def make(base):
    r = json.loads(base.with_suffix('.json').read_text())
    with np.load(base.with_name(base.stem+'_decisions.npz')) as z:
        x, ticks, end, layout = (z[k] for k in ('x','ticks','first_end','layout'))
        assert int(z['seed']) == r['seed'] and str(z['sha256']) == r['checkpoint_sha256']
    with np.load(base.with_name(base.stem+'_trace.npz')) as z:
        np.testing.assert_array_equal(layout, z['layout'])
        np.testing.assert_array_equal(z['pose_ticks'], np.arange(1,3001))
        q = z['pose'][:,layout[0],3:]
    n = r['n']
    q = np.concatenate((np.tile([0.,0.,0.,1.],(1,n,1)), q))
    rotations = Rotation.from_quat(q.reshape(-1,4))
    delta = np.rad2deg((rotations[n:]*rotations[:-n].inv()).as_rotvec()[:,0]).reshape(3000,n)
    cum = np.vstack((np.zeros(n), np.cumsum(delta, axis=0)))
    spans = cum[100:]-cum[:-100]
    live = end < 0
    row = r['rows'][0]
    np.testing.assert_allclose(spans.min(0)[live], np.asarray(row['min2'])[live], atol=.02)
    np.testing.assert_allclose(cum[-1,live]/360, np.asarray(row['turns'])[live], atol=.002)
    decision = np.flatnonzero((ticks >= 210) & (ticks <= 2880) & (ticks%10 == 0))
    t = ticks[decision]
    valid = (end[None,:] < 0) | (end[None,:] > t[:,None]+120)
    span_deg = spans[t+20]
    before = np.maximum(0,decision-5)
    # 0.5 s of sensor history, strictly ending at the current actor invocation.
    mean = np.stack([x[b:j+1].mean(0) for b,j in zip(before,decision)])
    change = x[decision]-x[before]
    np.savez_compressed(base.with_name(base.stem+'_examples.npz'), current=x[decision], mean=mean, change=change,
                        ticks=t, valid=valid, span_deg=span_deg, end=end, seed=r['seed'], sha256=r['checkpoint_sha256'])
    print(r['seed'], int(valid.sum()), int((valid & (span_deg<15)).sum()), flush=True)


if __name__=='__main__':
    make(Path(sys.argv[1]))
