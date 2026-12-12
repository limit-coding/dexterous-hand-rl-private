"""Choose index and ring motor closures geometrically before viewing any evaluation trajectory."""
import hashlib
import json
from itertools import product
from pathlib import Path
import sys
import mujoco as mj
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0,str(root))
from pad_contact_review import geometry
def compute():
    source=root/'持续实验/第三十轮/fusion_fixture30_A_initial.npz'
    control=root.parents[2]/'simtoolreal/assets/gmh15/control.json'
    c=json.loads(control.read_text())
    rest=np.array(c['initial_closure'])
    fp=np.array(c['finger_path_degrees'])
    model,data,pads,shells,adr,cube,qa=geometry()
    with np.load(source) as z:
        centre=z['pose'][0,0].astype(float)
        centre[:3]-=z['jitter_m'][0]
        initial=z['joints'][0,0]
    data.qpos[qa:qa+7]=centre[[0,1,2,6,3,4,5]]
    meshes=np.flatnonzero((model.geom_type==mj.mjtGeom.mjGEOM_MESH)&(model.geom_contype!=0))
    assert len(meshes)==22
    def pose(motors):
        j=initial.copy()
        for i in range(4):
            j[3+3*i:6+3*i]=np.radians([np.interp(motors[i],fp[:,0],fp[:,k]) for k in (1,2,3)])
        return j
    def gaps(motors,shift=(0,0,0)):
        data.qpos[adr]=pose(motors)
        data.qpos[qa:qa+3]=centre[:3]+.001*np.asarray(shift)
        mj.mj_kinematics(model,data)
        return np.array([1000*mj.mj_geomDistance(model,data,int(g),cube,.25,None) for g in meshes])
    np.testing.assert_allclose(pose(rest),initial,atol=2.e-6)
    tighter=rest.copy()
    for motor,pad in [(0,pads[1]),(2,pads[3])]:
        idx=np.where(meshes==pad)[0].item()
        options=np.arange(-25,26)*.001
        candidates=[]
        for off in options:
            v=tighter.copy()
            v[motor]+=off
            candidates.append(abs(gaps(v)[idx]-1.05))
        tighter[motor]+=options[np.argmin(candidates)]
    diff=tighter-rest
    modes=[rest,tighter,rest-diff]
    rows=[]
    for v in modes:
        g=gaps(v)
        worst=min(gaps(v,j).min() for j in product(np.linspace(-.5,.5,5),repeat=3))
        lower=float(worst-.125*np.sqrt(3))
        assert lower>0
        rows.append(dict(closure=v.tolist(),joints=pose(v).astype(float).tolist(),pad_mm=[float(g[np.where(meshes==x)[0].item()]) for x in pads],
                         min_box_bound_mm=lower))
    assert all(rows[1]['pad_mm'][i]<rows[0]['pad_mm'][i]<rows[2]['pad_mm'][i] for i in [1,3])
    return dict(arms=['original','closer','wider'],rows=rows,motor_delta=diff.tolist(),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),control_sha256=hashlib.sha256(control.read_bytes()).hexdigest(),
        primary='strict minute in closer versus original, intact hand',seeds=[824173,397561])
if __name__=='__main__':
    r=compute()
    p=here/'frozen.json'
    if p.exists():assert json.loads(p.read_text())==r
    else:p.write_text(json.dumps(r,indent=2,allow_nan=False))
    print(r['motor_delta'],[(a['pad_mm'],a['min_box_bound_mm']) for a in r['rows']])
