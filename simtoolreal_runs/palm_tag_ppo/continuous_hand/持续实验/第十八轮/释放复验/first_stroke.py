"""Reconstruct time of first drop and motion before/after the first motor command."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

def analyze(report):
    data=json.loads(report.read_text())
    initial_file=report.with_name(report.stem+'_initial.npz')
    with np.load(initial_file) as z:
        initial,jitter,layout=z['pose'],z['jitter_m'],z['layout']
    center=(initial[0,:,:3]-jitter).mean(axis=0)
    with np.load(report.with_name(report.stem+'_trace.npz')) as z:
        np.testing.assert_array_equal(layout,z['layout'])
        np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,data['steps']+1))
        pose=z['pose']
    out=[]
    for arm,ids,start in zip(data['rows'],layout,initial):
        p=pose[:,ids]
        escaped=(np.linalg.norm(p[:,:,:3]-center,axis=2)>.11)|(p[:,:,2]<.18)
        first=np.where(escaped.any(0),escaped.argmax(0)+1,-1)
        np.testing.assert_array_equal(first>0,arm['drops'])
        passed=np.asarray(arm['passed'])
        snapshots=[]
        for tick in (1,5,15,30,45,60,100,210):
            live=(first<0)|(first>tick)
            distance=np.linalg.norm(p[tick-1,:,:3]-start[:,:3],axis=1)*1000
            angle=(Rotation.from_quat(p[tick-1,:,3:])*Rotation.from_quat(start[:,3:]).inv()).magnitude()*180/np.pi
            snapshots.append(dict(second=tick*.02,still_held=int(live.sum()),
                                  median_shift_mm=float(np.median(distance[live])) if live.any() else None,
                                  median_angle_deg=float(np.median(angle[live])) if live.any() else None))
        bins=[0,30,60,100,210,500,1500,data['steps']]
        counts=[int(((first>lo)&(first<=hi)).sum()) for lo,hi in zip(bins,bins[1:])]
        out.append(dict(condition=arm['condition'],first_drop_tick=first.tolist(),pass_count=int(passed.sum()),
                        slow_without_drop=int(((first<0)&~passed).sum()),interval_ends_s=(np.array(bins[1:])*.02).tolist(),
                        dropped_per_interval=counts,snapshots=snapshots))
    return dict(seed=data['seed'],n=data['n'],rows=out)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('report',type=Path)
    path=parser.parse_args().report
    stats=analyze(path)
    out=path.with_name(path.stem+'_first_stroke.json')
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(stats,indent=2,allow_nan=False))
    tmp.replace(out)
