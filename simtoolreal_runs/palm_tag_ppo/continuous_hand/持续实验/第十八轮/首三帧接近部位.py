"""Track whether settling brings the cube near multiple fingers in the first 60 ms."""
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from pad_contact_review import geometry

def review(path):
    m,d,_,_,adr,cube,qadr=geometry()
    ids=np.flatnonzero((m.geom_type==mj.mjtGeom.mjGEOM_MESH)&(m.geom_contype!=0))
    parts=[m.mesh(int(m.geom_dataid[i])).name for i in ids]
    fingers=['thumb','index','middle','ring','pinky']
    groups=[np.array([s.startswith('right_'+f+'_') and '_camera_' not in s for s in parts]) for f in fingers]
    palm=~np.logical_or.reduce(groups)
    assert len(parts)==22 and palm.sum()==2
    with np.load(path) as z:
        positions=np.concatenate((z['initial'][None],z['bodies'][:,:,:,:7]))
        joints=np.concatenate((z['initial_joints'][None],z['joints']))
        shifts=z['shifts']
    rows=[]
    for shift,poses,q in zip(shifts,positions.transpose(1,0,2,3),joints.transpose(1,0,2,3)):
        times=[]
        for frame,(batch,h) in enumerate(zip(poses,q)):
            gap=np.empty((len(batch),len(ids)))
            for i,(p,angles) in enumerate(zip(batch,h)):
                d.qpos[adr]=angles
                d.qpos[qadr:qadr+7]=p[[0,1,2,6,3,4,5]]
                mj.mj_kinematics(m,d)
                gap[i]=[1000*mj.mj_geomDistance(m,d,int(g),cube,.25,None) for g in ids]
            finger_gaps=np.stack([gap[:,which].min(axis=1) for which in groups],axis=1)
            close=finger_gaps<=.5
            times.append(dict(time_ms=frame*20,starts=len(batch),
                              two_fingers_within_half_mm=int((close.sum(1)>=2).sum()),
                              thumb_plus_other_within_half_mm=int((close[:,0]&close[:,1:].any(1)).sum()),
                              palm_or_housing_within_one_mm=int((gap[:,palm].min(1)<=1).sum()),
                              median_palm_gap_mm=float(np.median(gap[:,palm].min(1)))))
        rows.append(dict(shift_mm=shift.tolist(),frames=times))
    return rows
if __name__=='__main__':
    path=Path(sys.argv[1])
    result=review(path)
    out=path.with_name(path.stem+'_finger_proximity.json')
    out.write_text(json.dumps(result,indent=2))
    for r in result:
        print(r['shift_mm'],[(t['two_fingers_within_half_mm'],t['palm_or_housing_within_one_mm']) for t in r['frames']])
