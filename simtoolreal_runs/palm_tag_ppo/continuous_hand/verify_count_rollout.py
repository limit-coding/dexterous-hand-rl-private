"""Read actual pre-step motor targets and check the elapsed count change up to each first terminal."""
import argparse
import json
from pathlib import Path
import numpy as np


def verify(report,cal_path):
    r=json.loads(report.read_text())
    cal=json.loads(cal_path.read_text())
    with np.load(report.with_name(report.stem+'_targets.npz')) as z:
        targets=z['target']
        layout=z['layout']
        rates=z['rates']
        assert int(z['seed'])==r['seed']
    with np.load(report.with_name(report.stem+'_trace.npz')) as z:
        poses=z['pose']
        np.testing.assert_array_equal(layout,z['layout'])
    assert len(targets)==len(poses)==3000
    center=np.array([.0038251280957919973,.13162714027292205,.2854683580897926])
    bad=(np.linalg.norm(poses[:,:,:3]-center,axis=2)>.11)|(poses[:,:,2]<.18)|~np.isfinite(poses).all(2)
    out=[]
    for i,(row,lanes,rate) in enumerate(zip(r['ranking'],layout,rates)):
        assert (row['cps'] is None and np.isinf(rate)) or row['cps']==rate
        np.testing.assert_array_equal(bad[:,lanes].any(0),row['drops'])
        # A step after termination may reset its motor register to the starting grasp.
        valid=~np.maximum.accumulate(bad[:,lanes],axis=0)[:-1]
        t=targets[:,lanes]
        over=np.zeros(valid.shape,bool)
        peaks=[]
        for j,tab in enumerate(cal['tables']):
            x,y=np.array(tab).T
            step=np.abs(np.diff(np.interp(t[:,:,j],x,y),axis=0))
            peaks.append(float(step[valid].max()/.02))
            over|=step>rate*.02+.03
        assert not (over&valid).any(),(i,peaks)
        out.append(dict(cps=row['cps'],verified_transitions=int(valid.sum()),max_observed_cps=peaks,
                        passed=sum(row['passed']),drops=sum(row['drops']),
                        median_turns=float(np.median(row['turns'])),
                        median_turns_among_successes=float(np.median(np.asarray(row['turns'])[row['passed']])) if any(row['passed']) else None))
    report.with_name(report.stem+'_motor_audit.json').write_text(json.dumps(dict(seed=r['seed'],rows=out),indent=2,allow_nan=False))
    print([(v['cps'],v['passed'],v['drops'],v['median_turns_among_successes']) for v in out])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    p.add_argument('calibration',type=Path)
    a=p.parse_args()
    verify(a.report,a.calibration)
