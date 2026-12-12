"""Locate backwards 100 ms strokes within the phase of the frozen hand controller."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def phases(params,count,hold):
    step=np.float32(params[0])*.02
    phase=np.float32(params[8])
    result=np.zeros(count)
    for tick in range(hold,count):
        result[tick]=phase%1.
        if (tick-hold)*.02>=np.float32(params[7]):
            phase=np.float32(phase+step)
    return result


def audit(report,lib,params,out):
    data=json.loads(report.read_text())
    weights=json.loads(lib.read_text())['weights'][1]
    row=next(r for r in data['ranking'] if r['weights']==weights)
    hold=30
    group=data['holds_ticks'].index(hold)
    ok=np.asarray(row['rows'][group]['passed'])
    with np.load(report.with_name(report.stem+'_trace.npz')) as z:
        pose=z['pose'][:,z['layout'][group,row['lane_group'],ok]]
    n=pose.shape[1]
    r=Rotation.from_quat(pose[249:,:,3:].reshape(-1,4))
    w=np.rad2deg((r[n:]*r[:-n].inv()).as_rotvec().reshape(-1,5,n,3).sum(axis=1)[:,:,0])/.1
    p=json.loads(params.read_text())[0]['params']
    phase=phases(p,3000,hold)[252::5]
    assert len(phase)==len(w)
    idx=np.minimum((phase*12).astype(int),11)
    blocks=[]
    for b in range(12):
        v=w[idx==b]
        blocks.append(dict(phase_center=(b+.5)/12,mean_speed_deg_s=v.mean(),reverse_fraction=(v<0).mean(),
                           count_negative=int((v<0).sum()),bins_per_trial=len(v)))
    out.write_text(json.dumps(dict(seed=data['seed'],passed=n,stats=blocks),indent=2))
    print(data['seed'],[(round(v['phase_center'],2),round(v['mean_speed_deg_s']),round(v['reverse_fraction'],2)) for v in blocks])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('report','library','params','out'):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    audit(a.report,a.library,a.params,a.out)
