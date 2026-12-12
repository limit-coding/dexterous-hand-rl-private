"""Freeze one axis and sign using only historical normal-contact, high-thumb minute trials."""
import hashlib
import json
import sys
from itertools import product
from pathlib import Path
import mujoco as mj
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0,str(root))
from pad_contact_review import geometry

baseline='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
def train():
    scores=[]
    seeds=[]
    sources=[]
    for prefix,arm in [('第二十七轮/fusion_uneven27','thumb_high_ring_low'),('第二十八轮/fusion_guardmaterial28','reference_scan')]:
        for lab in 'AB':
            p=root/'持续实验'/(prefix+'_'+lab+'.json')
            r=json.loads(p.read_text())
            row=next(v for v in r['rows'] if v['condition']==arm)
            assert r['steps']==3000 and r['n']==128 and r['radius_mm']==.5
            digest=r.get('checkpoint_sha256') or row['checkpoint_sha256']
            assert digest==baseline and row['finger_lag_ms']==[0,80,60,40,20]
            assert (row.get('pad_mu_by_finger') or row['finger_mu'])==[.65,.5,.5,.35,.5]
            with np.load(p.with_name(p.stem+'_initial.npz')) as z:
                j=z['jitter_m']*1000
                assert int(z['seed'])==r['seed'] and np.abs(j).max()<=.5
                idx=[v['condition'] for v in r['rows']].index(arm)
                np.testing.assert_allclose(z['offset_xyz_mm'][idx],[-.6,6.6,5.1])
                centre=z['pose'][idx,0].astype(float)
                centre[:3]-=j[0]*.001
                fingers=z['joints'][idx,0]
            y=np.array(row['passed'],dtype=float)
            phase=2*np.pi*np.array(r['phase'])
            design=np.column_stack([np.ones(len(j)),j,np.sin(phase),np.cos(phase)])
            scores.append(np.linalg.lstsq(design,y,rcond=None)[0][1:4])
            seeds.append(r['seed'])
            sources.append(dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    # One permissible translation, at most 0.35 mm, with an equally sized reverse control.
    # Bound the whole +/-0.5 mm box using a regular grid and translation Lipschitz continuity.
    m,d,_,_,adr,cube,qa=geometry()
    ids=np.flatnonzero((m.geom_type==mj.mjtGeom.mjGEOM_MESH)&(m.geom_contype!=0))
    assert len(ids)==22
    d.qpos[adr]=fingers
    d.qpos[qa+3:qa+7]=centre[[6,3,4,5]]
    mesh={}
    for axis in range(3):
        for sign in [-1,1]:
            delta=np.eye(3)[axis]*sign*.35
            gaps=[]
            for grid in product(np.linspace(-.5,.5,5),repeat=3):
                d.qpos[qa:qa+3]=centre[:3]+.001*(delta+grid)
                mj.mj_kinematics(m,d)
                gaps.append(1000*min(mj.mj_geomDistance(m,d,int(g),cube,.25,None) for g in ids))
            mesh[(axis,sign)]=float(min(gaps)-np.sqrt(3)*.125)
    mean=np.mean(scores,0)
    allowed=[a for a in range(3) if min(mesh[a,1],mesh[a,-1])>0]
    axis=max(allowed,key=lambda a:abs(mean[a]))
    sign=int(np.sign(mean[axis]))
    assert sign in [-1,1]
    delta=np.eye(3)[axis]*sign*.35
    return dict(seeds=seeds,sources=sources,model_sha=baseline,by_seed_slope_per_mm=np.asarray(scores).tolist(),
                mean_slope_per_mm=mean.tolist(),geometry_lower_bounds_mm={f'{a}_{s}':v for (a,s),v in mesh.items()},
                original=[-.6,6.6,5.1],selected_delta_mm=delta.tolist(),test_seeds=[628475,379152],
                primary='paired 60s strict pass, selected minus original',secondary='clear 1mm and pass; drops; reverse direction')
if __name__=='__main__':
    target=here/'frozen.json'
    result=train()
    if target.exists():
        assert json.loads(target.read_text())==result
    else:
        target.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result['selected_delta_mm'],result['by_seed_slope_per_mm'],result['geometry_lower_bounds_mm'])
