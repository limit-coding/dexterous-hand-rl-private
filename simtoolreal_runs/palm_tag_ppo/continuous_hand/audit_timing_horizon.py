"""Compare intermediate endpoints in the independent randomized 60-second trial."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def audit(path, out):
    report=json.loads(path.read_text())
    group=np.asarray(report['group'])
    ids=np.flatnonzero(group>=0)
    with np.load(path.with_name(path.stem+'_trace.npz')) as z:
        pose=z['pose'][:,ids]
    n=len(ids)
    q=np.concatenate((np.tile([0.,0.,0.,1.],(1,n,1)),pose[:,:,3:]))
    rot=Rotation.from_quat(q.reshape(-1,4))
    dx=(rot[n:]*rot[:-n].inv()).as_rotvec().reshape(3000,n,3)[:,:,0]
    cum=np.vstack((np.zeros(n),dx.cumsum(0)))/(2*np.pi)
    w=(cum[100:]-cum[:-100])*360
    d=np.asarray(report['drop_tick'])[ids]
    valid=np.isfinite(pose).all(2)
    rows=[]
    for t in (200,300,500,3000):
        alive=((d<0)|(d>t)) & valid[:t].all(0)
        slow=w[:t-99].min(0)<15.
        passes=alive & ~slow & (cum[t]>=.002*t)
        if t==3000:
            passes &= cum[t]-cum[t-500]>=1.
            np.testing.assert_array_equal(passes,np.asarray(report['passed'])[ids])
        for mode in (0,1):
            keep=group[ids]==mode
            rows.append(dict(seconds=.02*t,group=mode,passes=int((passes&keep).sum()),
                             slow_while_retained=int((slow&alive&keep).sum()),drops=int((~alive&keep).sum())))
    out.write_text(json.dumps(dict(seed=report['seed'],rows=rows),indent=2))
    print(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    audit(a.report,a.out)
