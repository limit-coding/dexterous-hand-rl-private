"""Project a desired periodic finger stroke onto a per-motor slew bound while preserving mean counts."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize


def wave_at(wave, phase):
    u=phase%1*len(wave)
    i=u.astype(int)
    cols=np.arange(7)
    return wave[i,cols]*(1-(u-i))+wave[(i+1)%len(wave),cols]*(u-i)


def plan(params,wave,calibration,speed_scale,budget,n=96):
    phase=np.arange(n)/n
    sample=np.broadcast_to(phase[:,None],(n,7)).copy()
    sample[:,5]+=params[5]
    desired=wave.mean(0)+(wave_at(wave,sample)-wave.mean(0))*params[1]
    desired[:,[2,5,3]]+=params[2:5]
    desired=np.clip(desired,0,1)
    step=budget/(n*params[0]*speed_scale)/10000
    diff=np.roll(np.eye(n),-1,axis=0)-np.eye(n)
    con=LinearConstraint(diff,-step,step)
    planned=desired.copy()
    audit=[]
    for j,pairs in enumerate(calibration['tables']):
        s,c=np.array(pairs).T
        initial_counts=np.interp(desired[:,j],s,c)/10000
        if np.max(np.abs(diff@initial_counts))<=step:
            projected=initial_counts
        else:
            def loss(x):
                e=x-initial_counts
                return .5*e@e,e
            mean=initial_counts.mean()
            keep_mean=LinearConstraint(np.full((1,n),1/n),mean,mean)
            sol=minimize(loss,np.full(n,mean),method='SLSQP',jac=True,
                         bounds=Bounds(initial_counts.min(),initial_counts.max()),constraints=[con,keep_mean],
                         options={'ftol':1.e-11,'maxiter':150})
            assert sol.success,sol.message
            projected=sol.x
            planned[:,j]=np.interp(projected*10000,c,s)
        assert np.max(np.abs(diff@projected))<=step+1.e-7
        assert abs(projected.mean()-initial_counts.mean())<1.e-7
        audit.append(dict(original_peak_cps=float(np.max(np.abs(diff@initial_counts))*10000*n*params[0]*speed_scale),
                          planned_peak_cps=float(np.max(np.abs(diff@projected))*10000*n*params[0]*speed_scale),
                          rms_target_shift_counts=float(np.sqrt(np.mean((projected-initial_counts)**2))*10000)))
    return dict(frequency_scale=speed_scale,budget=budget,residual=(planned-desired).tolist(),audit=audit)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('params','rhythm','cal','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    params=json.loads(a.params.read_text())[0]['params']
    with np.load(a.rhythm) as z:
        wave=z['gait'].astype(float)
    cal=json.loads(a.cal.read_text())
    rows=[plan(params,wave,cal,scale,7200.) for scale in (1.,.8,.65)]
    report=dict(params=params,source_sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in (a.params,a.rhythm,a.cal)},rows=rows)
    a.out.write_text(json.dumps(report,allow_nan=False))
    print([[round(r['audit'][i]['original_peak_cps']) for i in (2,5)] for r in rows])
