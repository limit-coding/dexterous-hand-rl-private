"""Determine the first failing 2 s window before a drop, from the saved cube poses."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def first_window(trace,report,center):
    with np.load(trace) as archive:
        poses=archive['pose']
    rows=report['rows']
    n=report['n_per_seed']
    for i,row in enumerate(rows):
        p=poses[:,i*n:(i+1)*n]
        xyz=p[:,:,:3]
        escaped=(np.linalg.norm(xyz-center,axis=-1)>.11)|(xyz[:,:,2]<.18)
        live=~np.maximum.accumulate(escaped,axis=0)
        q=np.concatenate((np.tile([0,0,0,1.],(1,n,1)),p[:,:,3:]))
        r=Rotation.from_quat(q.reshape(-1,4))
        inc=(r[n:]*r[:-n].inv()).as_rotvec().reshape(len(p),n,3)[:,:,0]
        cum=np.concatenate((np.zeros((1,n)),np.cumsum(inc,axis=0)))
        weak=(np.rad2deg(cum[100:]-cum[:-100])<15)&live[99:]
        seen=weak.any(0)
        onset=(weak[:,seen].argmax(0)+100)*.02
        print(json.dumps(dict(seed=row['seed'],controller='fusion' if row['setting'] else 'encoder',
                        delay=row.get('additional_force_delay_ms',0),dropped=int(escaped.any(0).sum()),
                        weak_window_while_live=int(sum(seen)),first_by_5s=int((onset<=5).sum()),
                        first_5_to_20s=int(((onset>5)&(onset<=20)).sum()),first_after_20s=int((onset>20).sum()))))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('trace',type=Path);parser.add_argument('report',type=Path)
    parser.add_argument('control',type=Path)
    args=parser.parse_args()
    first_window(args.trace,json.loads(args.report.read_text()),np.array(json.loads(args.control.read_text())['cube_position']))
