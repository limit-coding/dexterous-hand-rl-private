"""CPU-only independent verification from the 3,000 measured world poses of each trial."""
import json
from pathlib import Path
import argparse
import numpy as np
from scipy.spatial.transform import Rotation as R

def verify(trace,record,control):
    with np.load(trace) as z:p=z['pose']
    t,n,_=p.shape
    assert t==3000
    cfg=json.loads(control.read_text())
    q=np.vstack([np.tile([0,0,0,1.],(1,n,1)),p[:,:,3:]])
    r=R.from_quat(q.reshape(-1,4))
    d=(r[n:]*r[:-n].inv()).as_rotvec().reshape(t,n,3)
    cum=np.vstack([np.zeros(n),d[:,:,0].cumsum(0)])/(2*np.pi)
    escaped=((np.linalg.norm(p[:,:,:3]-cfg['cube_position'],axis=2)>.11)|(p[:,:,2]<.18)).any(0)
    window=360*(cum[100:]-cum[:-100]).min(0)
    tail=cum[-1]-cum[-501]
    valid=np.isfinite(p).all(axis=(0,2))
    passed=~escaped&valid&(cum[-1]>=6)&(tail>=1)&(window>=15)
    results=json.loads(record.read_text())
    _,s=next(iter(results['results'].items()))
    np.testing.assert_array_equal(passed,s['passed'])
    np.testing.assert_array_equal(escaped,s['drops'])
    np.testing.assert_allclose(cum[-1,~escaped],np.array(s['turns'])[~escaped],atol=.002)
    # Check how nearly the motion stays on the requested axis as a separate diagnostic.
    alignment=d[:,:,0].sum(0)/np.maximum(1e-8,np.linalg.norm(d,axis=2).sum(0))
    report=dict(seed=results['seed'],n=n,passed=int(passed.sum()),drops=int(escaped.sum()),
                median_turns=float(np.median(s['turns'])),median_tail=float(np.median(tail[~escaped])),
                median_min2_deg=float(np.median(window[~escaped])),
                pass_alignment_median=float(np.median(alignment[passed])) if passed.any() else None)
    record.with_name(record.stem+'_verified.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':
    root=Path(__file__).resolve().parents[3]
    p=argparse.ArgumentParser();p.add_argument('trace',type=Path);p.add_argument('record',type=Path)
    p.add_argument('--control',type=Path,default=root/'simtoolreal/assets/gmh15/control.json')
    args=p.parse_args();verify(args.trace,args.record,args.control)
