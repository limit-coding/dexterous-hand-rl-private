"""Review full cohorts up to termination, with the same 1.2 s landmark for all groups."""
import argparse
import json
from pathlib import Path
import numpy as np


def summarize(paths):
    arms={}
    for p in paths:
        data=json.loads(p.read_text())
        base=p.with_name(p.name.removesuffix('_approaches.json'))
        with np.load(base.with_suffix('.npz')) as a,np.load(base.with_name(base.name+'_gaps.npz')) as g:
            pose=a['pose'][[0,59],:,:3]
            gaps=g['gap_mm'][59].min(1)
            np.testing.assert_array_equal(a['arms'],[r['arm'] for r in data['rows']])
            np.testing.assert_array_equal(a['trials'],[r['trial'] for r in data['rows']])
            for i,r in enumerate(data['rows']):
                arms.setdefault(r['arm'],[]).append(dict(**r,gap_at_1p2=float(gaps[i]),
                                                  y_motion_mm=float(1000*(pose[1,i,1]-pose[0,i,1]))))
    out={}
    for name,rows in arms.items():
        outcomes={}
        for label in ('passed','intact_failed','dropped'):
            chosen=[r for r in rows if r['status']==label]
            outcomes[label]=dict(n=len(chosen),ever_near=sum(r['first_near_tick']>0 for r in chosen),
                                 near_frames_by_part=np.sum([r['frames_near'] for r in chosen],axis=0).tolist(),
                                 median_time_near_s=float(np.median([r['any_near_frames'] for r in chosen])*.02))
        live=[r for r in rows if r['live_frames']>=60]
        def early(r):
            return r['status']=='dropped' and r['live_frames']<210
        landmark={}
        for label,group in [('early_drop',[r for r in live if early(r)]),('pass60',[r for r in live if r['status']=='passed'])]:
            landmark[label]=dict(n=len(group),median_gap_mm=float(np.median([r['gap_at_1p2'] for r in group])),
                                 median_y_motion_mm=float(np.median([r['y_motion_mm'] for r in group])),
                                 ever_near_by_1p2=sum(0<r['first_near_tick']<=60 for r in group))
        out[name]=dict(n=len(rows),outcomes=outcomes,landmark=landmark)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('files',nargs='+',type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.files),indent=2,allow_nan=False))
