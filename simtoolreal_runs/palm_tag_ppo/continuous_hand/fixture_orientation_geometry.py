"""Evaluate the fixed grasp aperture against small release-angle errors on paired starts."""
import argparse
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from pad_contact_review import geometry


def test(design,seed,n):
    settings=json.loads(design.read_text())
    m,d,_,_,adr,cube,qadr=geometry()
    geoms=np.flatnonzero((m.geom_type==mj.mjtGeom.mjGEOM_MESH)&(m.geom_contype!=0))
    assert len(geoms)==22
    d.qpos[adr]=settings['joints_rad']
    rng=np.random.default_rng(seed)
    jitter=rng.uniform(-.5,.5,(n,3))*.001
    axes=rng.normal(size=(n,3))
    axes/=np.linalg.norm(axes,axis=1,keepdims=True)
    rows=[]
    for setting in settings['rows']:
        center=np.array(settings['nominal_xyz_m'])+np.array(setting['shift_mm'])*.001
        for cap in [0.,1.,2.,5.]:
            quats=Rotation.from_rotvec(axes*np.deg2rad(cap)).as_quat()
            gaps=np.empty(n)
            for i,(shift,quat) in enumerate(zip(jitter,quats)):
                d.qpos[qadr:qadr+3]=center+shift
                d.qpos[qadr+3:qadr+7]=quat[[3,0,1,2]]
                mj.mj_kinematics(m,d)
                gaps[i]=1000*min(mj.mj_geomDistance(m,d,int(g),cube,.25,None) for g in geoms)
            geometric_bound=setting['lower_bound_for_half_mm_box_mm']-54*np.sqrt(3)*np.sin(np.deg2rad(cap*.5))
            if setting['minimum_mm']>0 and geometric_bound>0:
                assert gaps.min()>=geometric_bound-1.e-4
            rows.append(dict(shift_mm=setting['shift_mm'],degrees=cap,clear=int((gaps>0).sum()),
                             min_mm=float(gaps.min()),p05_mm=float(np.quantile(gaps,.05)),
                             median_mm=float(np.median(gaps)),guaranteed_positive=bool(geometric_bound>0),
                             analytic_bound_mm=float(geometric_bound)))
    return dict(seed=seed,n=n,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('design',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    result=test(a.design,728361,2048)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False))
    for row in result['rows']:
        print(row['shift_mm'],row['degrees'],row['clear'],round(row['min_mm'],2))
