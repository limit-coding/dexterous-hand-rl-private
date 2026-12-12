"""Measure steady cube motion on matched successful trials from the recorded 50 Hz poses."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def motion_metrics(pose,start_tick=250):
    # Add world-frame increments at the original simulation rate, then aggregate in 100 ms bins.
    n=pose.shape[1]
    r=Rotation.from_quat(pose[start_tick-1:,:,3:].reshape(-1,4))
    increments=(r[n:]*r[:-n].inv()).as_rotvec().reshape(-1,5,n,3)
    velocity=np.rad2deg(increments.sum(axis=1))/.1
    vx=velocity[:,:,0]
    speed=np.linalg.norm(velocity,axis=2)
    signed_net=vx.mean(0)
    return dict(mean_forward_deg_s=signed_net,backwards_fraction=(vx<0.).mean(0),
                speed_sd_deg_s=vx.std(0),p90_minus_p10_deg_s=np.quantile(vx,.9,axis=0)-np.quantile(vx,.1,axis=0),
                axial_fraction=vx.sum(0)/speed.sum(0),
                rms_speed_change_deg_s=np.sqrt(np.square(np.diff(vx,axis=0)).mean(0)))


def analyze(report,library,dest):
    src=json.loads(report.read_text())
    weights=json.loads(library.read_text())['weights'][:2]
    rows=[next(v for v in src['ranking'] if v['weights']==w) for w in weights]
    hold=src['holds_ticks'].index(30)
    ok=np.all([r['rows'][hold]['passed'] for r in rows],axis=0)
    with np.load(report.with_name(report.stem+'_trace.npz')) as z:
        layout=z['layout']
        pose=z['pose']
    results=[motion_metrics(pose[:,layout[hold,r['lane_group'],ok]]) for r in rows]
    stats={}
    for name in results[0]:
        x,y=[s[name] for s in results]
        change=y-x
        dist=np.random.default_rng(86043).choice(change,(5000,len(x))).mean(1)
        stats[name]=dict(fifth=x.mean(),sixth=y.mean(),paired_delta=change.mean(),
                         paired_ci=np.quantile(dist,[.025,.975]).tolist())
    data=dict(seed=src['seed'],shared=int(ok.sum()),original_n=src['n'],interval_s=[5.,60.],bin_s=.1,stats=stats)
    dest.write_text(json.dumps(data,indent=2))
    print(src['seed'],data['shared'],stats)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('report','library','dest'):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    analyze(a.report,a.library,a.dest)
