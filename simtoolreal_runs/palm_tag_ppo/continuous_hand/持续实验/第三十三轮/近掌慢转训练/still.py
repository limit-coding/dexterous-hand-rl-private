"""Detect windows of sustained small full-3D pose excursions using all 50 Hz samples."""
import sys,json
from pathlib import Path
import numpy as np

def measure(stem):
    r=json.loads(stem.with_suffix('.json').read_text())
    with np.load(str(stem)+'_trace.npz') as z:
        pose,layout=z['pose'],z['layout']
        np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,3001))
    with np.load(str(stem)+'_initial.npz') as z:
        initial=z['pose']
        np.testing.assert_array_equal(layout,z['layout'])
    names=[s['condition'] for s in r['rows']]
    f=[]
    # Start at release and every decision thereafter. Exclude spans crossing 10 s for phase-specific reports.
    starts=np.arange(30,2901,5)
    offsets=np.arange(101)
    for arm,row in enumerate(r['rows']):
        assert not any(row['invalid'])
        trials=[]
        for j,lane in enumerate(layout[arm]):
            p=np.vstack((initial[arm,j],pose[:,lane]))
            q=p[:,3:7].astype(float)
            q/=np.linalg.norm(q,axis=1,keepdims=True)
            last=row['first_drop_tick'][j]
            eligible=(last<0)|(starts+100<last)
            ref=starts[eligible]
            indices=ref[:,None]+offsets
            xyz=p[:,:3].astype(float)
            wander=np.linalg.norm(xyz[indices]-xyz[ref,None],axis=2).max(1)
            dots=np.abs((q[indices]*q[ref,None]).sum(2))
            quiet=(wander<=.002)&(dots.min(1)>=np.cos(np.deg2rad(3)/2))
            early=ref+100<=500
            late=ref>=500
            trials.append(dict(early_any=bool(any(quiet&early)),late_any=bool(any(quiet&late)),
                early_count=int((quiet&early).sum()),late_count=int((quiet&late).sum()),
                late_eligible=int(late.sum()),late_first_start_s=float(ref[quiet&late][0]/50) if any(quiet&late) else None,
                held=last<0,passed=bool(row['passed'][j])))
        f.append(trials)
    out=dict(seed=r['seed'],n=r['n'],names=names,duration_s=2,grid_s=.1,observation_Hz=50,
             max_center_displacement_mm=2,max_relative_orientation_deg=3,trials=f)
    stem.with_name(stem.name+'_quiet.json').write_text(json.dumps(out,allow_nan=False))
if __name__=='__main__':measure(Path(sys.argv[1]))
