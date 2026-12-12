"""Separate first five seconds of matched runs from the subsequent experimental motion."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def audit(path):
    data=json.loads(path.read_text())
    center=np.asarray(json.loads((Path(__file__).resolve().parents[3]/'simtoolreal/assets/gmh15/control.json').read_text())['cube_position'])
    with np.load(path.with_name(path.stem+'_trace.npz')) as z:
        layout=z['layout']
        p=z['pose'][:250]
    n=p.shape[1]
    q=np.concatenate((np.tile([0.,0.,0.,1.],(1,n,1)),p[:,:,3:]))
    r=Rotation.from_quat(q.reshape(-1,4))
    dx=(r[n:]*r[:-n].inv()).as_rotvec().reshape(250,n,3)[:,:,0]
    cum=np.vstack((np.zeros(n),np.rad2deg(dx).cumsum(0)))
    early_drop=((np.linalg.norm(p[:,:,:3]-center,axis=2)>.11)|(p[:,:,2]<.18)).any(0)[layout]
    pre_qual=(np.isfinite(p).all(axis=(0,2))&((cum[100:]-cum[:-100]).min(0)>=15.))[layout] & ~early_drop
    results=[]
    for i,row in enumerate(data['rows']):
        detail={}
        both=pre_qual[0]&pre_qual[i]
        for metric in ('passed','drops'):
            x,y=[np.asarray(data['rows'][k][metric],bool) for k in (0,i)]
            detail[metric]=[int(x[both].sum()),int(y[both].sum())]
        assert np.all(pre_qual[i] | ~np.asarray(row['passed']))
        results.append(dict(arm=i,pre_qual=int(pre_qual[i].sum()),pre_drop=int(early_drop[i].sum()),
                            shared_pre_qual=int(both.sum()),conditional=detail))
    print(data['seed'],results)
    path.with_name(path.stem+'_entry_audit.json').write_text(json.dumps(dict(seed=data['seed'],rows=results),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('reports',nargs='+',type=Path)
    for report in parser.parse_args().reports:
        audit(report)
