"""Locate slow two-second windows using measured poses of uninterrupted survivors."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

def analyze(path):
    report=json.loads(path.read_text())
    with np.load(path.with_name(path.stem+'_trace.npz')) as z:
        pose,layout=z['pose'],z['layout']
        np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,report['steps']+1))
    steps=report['steps']
    assert steps in (3000,9000)
    rows=[]
    for arm,ids in zip(report['rows'],layout):
        live=np.flatnonzero(~np.array(arm['drops'],bool)&~np.array(arm['invalid'],bool))
        sub=[]
        for start in range(0,len(live),16):
            trials=live[start:start+16]
            n=len(trials)
            quats=np.concatenate((np.tile([0,0,0,1.],(1,n,1)),pose[:,ids[trials],3:]))
            q=Rotation.from_quat(quats.reshape(-1,4))
            rotation=(q[n:]*q[:-n].inv()).as_rotvec().reshape(steps,n,3)[:,:,0]
            cum=np.vstack([np.zeros(n),np.rad2deg(rotation).cumsum(0)])
            speed=cum[100:]-cum[:-100]
            np.testing.assert_allclose(speed.min(0),np.array(arm['min2'])[trials],atol=.02)
            bad=speed<15
            for j,trial in enumerate(trials):
                runs=np.flatnonzero(bad[:,j])
                # A late failure requires an entire slow window after 4.2 seconds.
                first=next(iter(runs),None)
                last=next(iter(runs[::-1]),None)
                sub.append(dict(trial=int(trial),passed=bool(arm['passed'][trial]),
                                min_deg=float(speed[:,j].min()),net=float(cum[-1,j]/360),
                                first_window_start=None if first is None else int(first),
                                last_window_start=None if last is None else int(last),
                                late_window=bool(bad[210:,j].any()),release_window=bool(bad[:1,j].any()),
                                overlapping_first_4p2=bool(bad[:210,j].any()),
                                worst_window_start=int(speed[:,j].argmin())))
        fans=[r for r in sub if r['first_window_start'] is not None]
        rows.append(dict(condition=arm['condition'],survived=len(sub),n=len(ids),passed=sum(r['passed'] for r in sub),
                         slow=len(fans),only_before_4p2=sum(not r['late_window'] for r in fans),
                         only_from_4p2=sum(not r['overlapping_first_4p2'] for r in fans),
                         both=sum(r['overlapping_first_4p2'] and r['late_window'] for r in fans),
                         first_two_seconds_slow=sum(r['release_window'] for r in fans),trials=sub))
    dest=path.with_name(path.stem+'_slow_windows.json')
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(seed=report['seed'],steps=steps,rows=rows),allow_nan=False))
    tmp.replace(dest)
    print([{k:v for k,v in r.items() if k!='trials'} for r in rows],flush=True)
if __name__=='__main__':
    analyze(Path(sys.argv[1]))
