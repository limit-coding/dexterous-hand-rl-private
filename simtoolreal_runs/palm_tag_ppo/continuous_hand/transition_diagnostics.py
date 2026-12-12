"""Audit a matched 60 s transition validation and localize continuity failures."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def audit(record, output, anchor):
    report = json.loads(record.read_text())
    weights = json.loads(anchor.read_text())['weights']
    center = np.asarray(json.loads((Path(__file__).resolve().parents[3]/'simtoolreal/assets/gmh15/control.json').read_text())['cube_position'])
    results = []
    with np.load(record.with_name(record.stem+'_trace.npz')) as z:
        p, layout = z['pose'], z['layout']
        initial = z['initial_quats'] if 'initial_quats' in z else np.tile([0.,0.,0.,1.],(p.shape[1],1))
    assert len(p)==3000
    n = report['n']
    for candidate in report['ranking']:
        name = 'original' if not any(candidate['weights']) else ('transition5' if candidate['weights']==weights else 'challenger')
        for k,(hold,expected) in enumerate(zip(report['holds_ticks'],candidate['rows'])):
            xyzq = p[:,layout[k,candidate['lane_group']]]
            escaped = (np.linalg.norm(xyzq[:,:,:3]-center,axis=2)>.11) | (xyzq[:,:,2]<.18)
            live = ~np.maximum.accumulate(escaped,axis=0)
            dropped = escaped.any(0)
            valid = np.isfinite(xyzq).all(axis=(0,2))
            q = np.concatenate((initial[layout[k,candidate['lane_group']]][None],xyzq[:,:,3:]))
            rot = Rotation.from_quat(q.reshape(-1,4))
            dx = (rot[n:]*rot[:-n].inv()).as_rotvec().reshape(3000,n,3)[:,:,0]
            cum = np.concatenate((np.zeros((1,n)),np.cumsum(dx,axis=0)))/(2*np.pi)
            window = (cum[100:]-cum[:-100])*360
            tail = cum[-1]-cum[-501]
            ok = ~dropped & valid & (cum[-1]>=6) & (tail>=1) & (window.min(0)>=15)
            np.testing.assert_array_equal(ok,expected['passed'])
            np.testing.assert_array_equal(dropped,expected['drops'])
            ratio = (window<15) & live[99:]
            slow = ratio.any(0)
            first = (ratio[:,slow].argmax(0)+100)*.02
            intact_slow = ratio[:,slow & ~dropped]
            first_intact = (intact_slow.argmax(0)+100)*.02
            active_start = hold*.02
            results.append(dict(policy=name,steady_adjustment=candidate.get('steady_adjustment'),
                                intact_first_weak_by_5s=int((first_intact<=5).sum()),
                                intact_first_weak_after_5s=int((first_intact>5).sum()),hold_s=active_start,passes=int(ok.sum()),drops=int(dropped.sum()),
                                slow=int(slow.sum()),weak_by_5s=int((first<=5).sum()),weak_after_5s=int((first>5).sum()),
                                no_drop_failed=int((~ok&~dropped).sum()), non_drop_net_under6=int(((cum[-1]<6)&~dropped).sum()),
                                non_drop_tail_under1=int(((tail<1)&~dropped).sum()),
                                pass_turns_median=float(np.median(cum[-1,ok])) if ok.any() else None))
    data = dict(source=record.name,n=n,radius_mm=report['radius_mm'],rows=results)
    output.write_text(json.dumps(data,indent=2))
    print(results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('anchor',type=Path)
    opts=p.parse_args()
    audit(opts.report,opts.output,opts.anchor)
