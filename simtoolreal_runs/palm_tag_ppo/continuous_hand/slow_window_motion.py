"""Decompose the first subthreshold two-second window of retained cubes from actual poses."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def analyze(path):
    report = json.loads(path.read_text())
    with np.load(path.with_name(path.stem+'_trace.npz')) as z:
        layout, pose = z['layout'], z['pose']
        np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,3001))
    out = []
    for i,(r,ids) in enumerate(zip(report['rows'],layout)):
        keep = ~np.asarray(r['drops']) & ~np.asarray(r['invalid'])
        ids = ids[keep]
        n = len(ids)
        q = Rotation.from_quat(pose[:,ids,3:].reshape(-1,4))
        rot = (q * Rotation.concatenate([Rotation.identity(n),q[:-n]]).inv()).as_rotvec().reshape(3000,n,3)
        deg = np.rad2deg(rot)
        forward = np.maximum(deg[:,:,0],0)
        backward = np.maximum(-deg[:,:,0],0)
        path_len = np.linalg.norm(deg,axis=2)
        def two_second(arr):
            accum = np.vstack([np.zeros(n),arr.cumsum(0)])
            return accum[100:]-accum[:-100]
        f,b,travel = [two_second(x) for x in (forward,backward,path_len)]
        net = f-b
        slow = net < 15
        np.testing.assert_allclose(net.min(0),np.asarray(r['min2'])[keep],atol=.02)
        # First crossing can be just below 15 degrees by construction. The worst window
        # quantifies how severe the excursion became, without treating a drop as a stall.
        bad = slow.any(0)
        results = []
        for which,ticks in [('first',slow.argmax(0)),('worst',net.argmin(0))]:
            lanes = np.flatnonzero(bad)
            at = ticks[lanes]
            for phase,s in [('all',np.ones(len(lanes),bool)),('before5s',at<=150),('after5s',at>150)]:
                t,j = at[s],lanes[s]
                if not len(j):
                    continue
                samples = {'net_deg':net[t,j],'forward_deg':f[t,j],'backward_deg':b[t,j],
                           'rotation_path_deg':travel[t,j], 'end_s':(t+100)*.02}
                results.append(dict(window=which,period=phase,n=len(j),
                                    low_motion_lt15deg=int((travel[t,j]<15).sum()),
                                    net_reverse=int((net[t,j]<0).sum()),
                                    backward_gt15deg=int((b[t,j]>15).sum()),
                                    quartiles={k:np.quantile(v,[.25,.5,.75]).tolist() for k,v in samples.items()}))
        # Compare retained failures to successful lanes at the identical elapsed time.
        good = np.flatnonzero(np.asarray(r['passed'])[keep])
        reference = []
        if len(good) and bad.any():
            failed = np.flatnonzero(bad)
            for label,indices in [('first',slow.argmax(0)),('worst',net.argmin(0))]:
                times = indices[failed]
                comparisons = {}
                for variable,values in [('forward_deg',f),('backward_deg',b),('rotation_path_deg',travel)]:
                    same_time = np.median(values[times[:,None],good[None,:]],axis=1)
                    observed = values[times,failed]
                    comparisons[variable] = dict(failed_median=float(np.median(observed)),
                                                 success_reference_median=float(np.median(same_time)),
                                                 median_within_time_difference=float(np.median(observed-same_time)))
                reference.append(dict(window=label,measures=comparisons))
        out.append(dict(time_matched_success=reference,condition=r.get('condition',str(i)),intact=int(keep.sum()),
                        intact_with_slow=int(bad.sum()),windows=results))
    dest = path.with_name(path.stem+'_slow_motion.json')
    dest.write_text(json.dumps(dict(seed=report['seed'],rows=out),indent=2))
    print([(r['condition'],r['intact_with_slow'],[(w['low_motion_lt15deg'],w['net_reverse'],w['backward_gt15deg'])
          for w in r['windows'] if w['window']=='worst' and w['period']=='all']) for r in out])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    analyze(p.parse_args().path)
