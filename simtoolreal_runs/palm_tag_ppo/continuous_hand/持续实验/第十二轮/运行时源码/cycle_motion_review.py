"""Independently verify the 100 ms backward metric from cube quaternion trajectories."""
import argparse
import json
from pathlib import Path
import numpy as np
from stroke_smoothness import motion_metrics


def audit(path):
    r=json.loads(path.read_text())
    assert r['steps']==3000 and [x['condition'] for x in r['rows']]==['cycle_0','cycle_1']
    with np.load(path.with_name(path.stem+'_trace.npz')) as f:
        layout,pose=f['layout'],f['pose']
        np.testing.assert_array_equal(f['pose_ticks'],np.arange(1,3001))
    by_arm=[]
    for ids,row in zip(layout,r['rows']):
        passed=np.asarray(row['passed'])
        valid=np.full(r['n'],np.nan)
        if passed.any():
            valid[passed]=motion_metrics(pose[:,ids[passed]])['backwards_fraction']
            # Close-to-zero net rotation can change sign at float32 precision.
            np.testing.assert_allclose(valid[passed],row['backward_per_pass'],atol=1/550+1.e-8,rtol=0)
        by_arm.append(valid)
    shared=np.isfinite(by_arm).all(axis=0)
    means=[float(v[shared].mean()) for v in by_arm] if shared.any() else [None,None]
    result=dict(seed=r['seed'],shared_passes=int(shared.sum()),shared_trials=np.flatnonzero(shared).tolist(),
                means=means,paired_delta=(by_arm[1][shared]-by_arm[0][shared]).tolist())
    path.with_name(path.stem+'_motion.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(r['seed'],result['shared_passes'],means)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    audit(p.parse_args().path)
