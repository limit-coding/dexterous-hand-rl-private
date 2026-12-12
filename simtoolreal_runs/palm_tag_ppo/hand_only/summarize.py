"""Separate end points, return-to-zero switches and movements during attempted strokes."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R


def summarize(out):
    with np.load(out/'paired_trace.npz') as archive:
        data = {k:archive[k] for k in ('phase','switch','error','active','hold','encoder')}
    results=json.loads((out/'paired.json').read_text())
    readings=np.load(out/'external_fixes.npz')
    external={j: readings['fixes'][:,i] for i,j in enumerate(readings['indices'])}
    n=results[0]['n']
    for g,row in enumerate(results):
        sl=slice(g*n,(g+1)*n)
        changed=data['switch'][:,sl]
        end=(data['phase'][:,sl] % 2 == 1) & changed
        errors=data['error'][:,sl][end]
        row['endpoints']=dict(count=int(len(errors)),outside_5deg=int((errors>=5).sum()),
                              median_deg=float(np.median(errors)) if len(errors) else None,
                              p95_deg=float(np.percentile(errors,95)) if len(errors) else None,
                              trials_without_endpoint=int((~end.any(0)).sum()))
        if g<2:
            continue
        attempted=measured=stalled=0
        for j in range(g*n,(g+1)*n):
            for lo in range(0,len(data['phase'])-20,20):
                r=slice(lo,lo+21)
                if (not data['active'][r,j].all() or data['hold'][r,j].any() or
                    np.ptp(data['phase'][r,j]) or np.ptp(data['encoder'][r,j]*.5,axis=0).max()<.05):
                    continue
                attempted+=1
                q=external[j][lo//4:(lo+20)//4+1,3:]
                if np.isfinite(q).all():
                    measured+=1
                    angle=np.degrees((R.from_quat(q[0]).inv()*R.from_quat(q)).magnitude())
                    stalled+=int(angle.max()<2)
        row['motion_windows']=dict(eligible=attempted,external_measured=measured,
                                   small_cube_motion=stalled)
    (out/'summary.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    summarize(Path(__file__).resolve().parent/'pilot')
