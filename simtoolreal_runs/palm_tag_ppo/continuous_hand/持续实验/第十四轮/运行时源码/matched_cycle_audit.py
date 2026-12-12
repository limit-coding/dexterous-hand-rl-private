"""Check replica spread and detect the first unequal sample of each matched cube pose."""
import argparse
import json
from pathlib import Path

import numpy as np
from material_results import compare


def load(path):
    r=json.loads(path.read_text())
    with np.load(path.with_name(path.stem+'_trace.npz')) as z:
        layout=z['layout']
        assert layout.shape==(1,r['n'])
        np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,3001))
        pose=z['pose'][:,layout[0]]
    return r,layout,pose


def audit(paths):
    ref,layout,pose=load(paths[0])
    rng=np.random.default_rng(ref['seed'])
    rows=[]
    for path in paths[1:]:
        report,other,trajectory=load(path)
        for k in ('seed','phase','steps','n','frozen_entry','radius_mm'):
            assert ref[k]==report[k]
        np.testing.assert_array_equal(layout,other)
        a,b=ref['rows'][0],report['rows'][0]
        diff=np.any(pose!=trajectory,axis=2)
        first=np.where(diff.any(0),diff.argmax(0)+1,3001)
        distances=np.linalg.norm(pose[:200,:,:3]-trajectory[:200,:,:3],axis=2)*1000
        rows.append(dict(run=path.stem,setting=b['setting'],first_changed_tick=first.tolist(),
                         identical_at_every_frame_through_4s=int((first>200).sum()),
                         p95_peak_position_difference_by_4s_mm=float(np.quantile(distances.max(0),.95)),
                         passed=[sum(a['passed']),sum(b['passed'])],dropped=[sum(a['drops']),sum(b['drops'])],
                         paired={k:compare(np.array(a[k]),np.array(b[k]),rng) for k in ('passed','drops')}))
    return dict(reference=paths[0].stem,seed=ref['seed'],n=ref['n'],contrasts=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('reports',nargs=3,type=Path)
    args=p.parse_args()
    output=audit(args.reports)
    args.out.write_text(json.dumps(output,indent=2,allow_nan=False))
