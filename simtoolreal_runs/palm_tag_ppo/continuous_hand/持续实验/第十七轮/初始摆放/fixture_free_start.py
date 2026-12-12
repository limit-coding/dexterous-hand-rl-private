"""Find a nearby, non-intersecting cube placement with the original hand posture."""
import argparse
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from scipy.optimize import differential_evolution
from pad_contact_review import geometry


def design(path):
    m,d,_,_,adr,cube,qadr=geometry()
    ids=np.flatnonzero((m.geom_type==mj.mjtGeom.mjGEOM_MESH)&(m.geom_contype!=0))
    names=[m.mesh(int(m.geom_dataid[g])).name for g in ids]
    assert len(ids)==22
    with np.load(path) as z:
        start=z['pose'][0,0].astype(float)
        origin=start[:3]-z['jitter_m'][0]
        joints=z['joints'][0,0]
    d.qpos[adr]=joints
    d.qpos[qadr+3:qadr+7]=start[[6,3,4,5]]
    def gaps(shift):
        d.qpos[qadr:qadr+3]=origin+np.asarray(shift)*.001
        mj.mj_kinematics(m,d)
        return np.array([1000*mj.mj_geomDistance(m,d,int(g),cube,.25,None) for g in ids])
    def describe(shift):
        dist=gaps(shift)
        bound=float(dist.min()-np.linalg.norm([.5,.5,.5]))
        return dict(shift_mm=np.asarray(shift).tolist(),minimum_mm=float(dist.min()),
                    lower_bound_for_half_mm_box_mm=bound,
                    closest=names[int(np.argmin(dist))],gaps_mm=dict(zip(names,dist.tolist())))
    rows=[describe([0.,0.,0.])]
    for target in (1.1,1.6,2.1):
        def loss(x):
            # Search for a short translation, penalizing any unmet mesh clearance.
            return np.linalg.norm(x)+200*max(0.,target+.09-gaps(x).min())
        result=differential_evolution(loss,[(-9.,9.)]*3,seed=294153,popsize=10,tol=.0005)
        shift=np.round(result.x,1)
        row=describe(shift)
        assert row['minimum_mm']>=target and row['lower_bound_for_half_mm_box_mm']>0
        rows.append(row)
    return dict(source=path.name,palm_fixed=True,nominal_xyz_m=origin.tolist(),joints_rad=joints.tolist(),rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('initial',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    r=design(a.initial)
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False))
    print([(v['shift_mm'],round(v['minimum_mm'],2),round(v['lower_bound_for_half_mm_box_mm'],2)) for v in r['rows']])
