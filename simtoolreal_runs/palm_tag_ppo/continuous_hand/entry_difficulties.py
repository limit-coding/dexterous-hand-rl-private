"""Export training-only starts at which all three frozen openings failed."""
import argparse
import json
from pathlib import Path

import numpy as np


def export(report,output):
    data=json.loads(report.read_text())
    assert data['mode']=='fit' and len(data['arms'])==3
    with np.load(report.with_name(report.stem+'_trace.npz')) as trace:
        layout=trace['layout']
        q=trace['initial_quats'][layout]
        np.testing.assert_array_equal(q[0],q[1])
        np.testing.assert_array_equal(q[0],q[2])
        offsets=trace['offsets']
        tilt=trace['tilt']
        frames=trace['decision_frames']
    passed=np.asarray(data['passed'])[layout]
    dropped=np.asarray(data['drops'])[layout]
    success_count=passed.sum(0)
    difficult=np.flatnonzero(success_count==0)
    desc={}
    for name,group in [('flat',~tilt),('tilted',tilt)]:
        desc[name]=dict(n=int(group.sum()),pass_counts=np.bincount(success_count[group],minlength=4).tolist(),
                        each_passed=passed[:,group].sum(1).tolist(),each_dropped=dropped[:,group].sum(1).tolist())
    np.savez_compressed(output,offsets=offsets[difficult],quats=q[0,difficult],tilt=tilt[difficult],
                        original=difficult,seed=data['seed'])
    output.with_suffix('.json').write_text(json.dumps(dict(seed=data['seed'],n=data['n'],arms=data['arms'],hard=len(difficult),
                                                         strata=desc,feature_shape=list(frames.shape)),indent=2))
    print(desc,'hard',len(difficult))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    export(a.report,a.output)
