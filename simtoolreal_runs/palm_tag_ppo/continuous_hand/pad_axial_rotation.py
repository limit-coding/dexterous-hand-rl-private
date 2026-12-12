"""Check accumulated fixed-axis twist directly from absolute cube orientations."""
import argparse
import json
from pathlib import Path

import numpy as np


def twist(q):
    # q is [x,y,z,w]. Under a sign flip, twice atan2 changes by 2 pi.
    norm=np.linalg.norm(q,axis=-1)
    np.testing.assert_allclose(norm,1.,atol=1.e-4)
    projection=np.hypot(q[...,0],q[...,3])/norm
    if np.any(projection<1.e-5):
        raise ValueError('Twist about the target axis is singular on this trajectory')
    phase=2*np.arctan2(q[...,0],q[...,3])
    angle=np.rad2deg(np.unwrap(phase,axis=0))
    tilt=np.rad2deg(2*np.arccos(np.clip(projection,0.,1.)))
    return angle,tilt


def check(report_path,archive):
    raw=json.loads(report_path.read_text())
    rows={r['condition']:r for r in raw['rows']}
    result=[]
    with np.load(archive) as z:
        assert int(z['seed'])==raw['seed']
        pose=z['pose']
        assert len(pose)==raw['steps'] and raw['steps'] in (3000,9000)
        for arm in np.unique(z['arms']):
            mask=z['arms']==arm
            ids=z['trials'][mask]
            row=rows[str(arm)]
            np.testing.assert_array_equal(np.sort(ids),np.flatnonzero(row['passed']))
            initial=np.tile([0.,0.,0.,1.],(1,len(ids),1))
            angles,tilt=twist(np.concatenate((initial,pose[:,mask,3:])))
            min2=(angles[100:]-angles[:-100]).min(0)
            ends=np.arange(3000,len(angles),3000)
            segments=(angles[ends]-angles[ends-3000])/360
            tails=(angles[ends]-angles[ends-500])/360
            passed=(min2>=15)&(segments>=6).all(0)&(tails>=1).all(0)
            turns=angles[-1]/360
            diff=turns-np.asarray(row['turns'])[ids]
            result.append(dict(arm=str(arm),original_passes=len(ids),twist_passes=int(passed.sum()),
                               twist_passed_ids=ids[passed].tolist(),failed_min2_ids=ids[min2<15].tolist(),
                               failed_minute_turns_ids=ids[(segments<6).any(0)].tolist(),
                               failed_tail_ids=ids[(tails<1).any(0)].tolist(),net_turn_difference_median=float(np.median(diff)),
                               max_abs_turn_difference=float(np.max(np.abs(diff))),
                               max_observed_axis_tilt_deg=float(tilt.max()),original_ids=ids.tolist(),
                               twist_turns=turns.tolist(),min_twist_2s_deg=min2.tolist()))
    return dict(seed=raw['seed'],steps=raw['steps'],total_starts_per_arm=raw['n'],rows=result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    p.add_argument('archive',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(check(a.report,a.archive),indent=2,allow_nan=False))
