"""Inspect the initial cube against every solid hand mesh before the first dynamics step."""
import argparse
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from pad_contact_review import geometry


def check(path):
    m,d,_,_,adr,cube,qadr=geometry()
    ids=np.flatnonzero((m.geom_type==mj.mjtGeom.mjGEOM_MESH)&(m.geom_contype!=0))
    names=[m.mesh(int(m.geom_dataid[i])).name for i in ids]
    assert len(names)==len(set(names))==22
    with np.load(path) as z:
        pose,joints,jitter=[z[k] for k in ('pose','joints','jitter_m')]
        if 'offset_xyz_mm' in z:
            offsets=z['offset_xyz_mm']
        else:
            offsets=np.zeros((len(pose),3))
            offsets[:,1]=z['offset_y_mm']
        seed=int(z['seed'])
    assert joints.shape==(*pose.shape[:2],15)
    gaps=np.zeros((*pose.shape[:2],len(ids)))
    for j,(group,q) in enumerate(zip(pose,joints)):
        np.testing.assert_allclose(group[:,:3]-pose[0,:,:3],np.broadcast_to(offsets[j]*.001,group[:,:3].shape),atol=3.e-8)
        for k,(p,h) in enumerate(zip(group,q)):
            d.qpos[adr]=h
            d.qpos[qadr:qadr+7]=p[[0,1,2,6,3,4,5]]
            mj.mj_kinematics(m,d)
            gaps[j,k]=[1000*mj.mj_geomDistance(m,d,int(g),cube,.25,None) for g in ids]
    summaries=[]
    for shift,g in zip(offsets,gaps):
        nearest=g.min(1)
        summaries.append(dict(shift_mm=shift.tolist(),minimum_mm=float(nearest.min()),median_mm=float(np.median(nearest)),
                              negative=int((nearest<0).sum()),below_minus_1mm=int((nearest< -1).sum()),
                              closest_parts={names[i]:int((g.argmin(1)==i).sum()) for i in np.unique(g.argmin(1))},
                              minimum_by_start_mm=nearest.tolist()))
    return dict(seed=seed,n=len(jitter),rows=summaries)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    a=p.parse_args()
    r=check(a.path)
    a.path.with_name(a.path.stem+'_mesh.json').write_text(json.dumps(r,indent=2,allow_nan=False))
    print([(x['shift_mm'],x['minimum_mm'],x['negative']) for x in r['rows']])
