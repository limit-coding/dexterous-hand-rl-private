"""Check the two PPO distance thresholds on sampled live frames from the thumb-high condition."""
import json
from pathlib import Path
import sys
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[2]))
from palm_mesh_review import fixed_geometry

parts=json.loads((folder.parents[1]/'第十二轮/palm_fixed_planes12.json').read_text())['parts']
model,data,geoms,cube,address=fixed_geometry()
results=[]
for lab in 'AB':
    stem='fusion_uneven27_'+lab
    raw=json.loads((folder.parents[1]/'第二十七轮'/(stem+'.json')).read_text())
    row=next(r for r in raw['rows'] if r['condition']=='thumb_high_ring_low')
    assert not any(row['invalid'])
    drops=np.asarray(row['first_drop_tick'])
    ticks=np.arange(211,501)
    eligible=(drops[None,:]<0)|(ticks[:,None]<drops[None,:])
    with np.load(folder/(stem+'_handoff12.npz')) as z:
        col=list(z['names']).index('thumb_high_ring_low')
        pool=z['pose'][ticks-1,col][eligible]
    rng=np.random.default_rng(raw['seed']+316)
    poses=pool[rng.choice(len(pool),2048,replace=False)]
    matrix=Rotation.from_quat(poses[:,3:]).as_matrix()
    planes=[]
    for part in parts:
        n=np.asarray(part['normals'])
        radius=.027*np.abs(np.einsum('ni,tij->tnj',n,matrix)).sum(2)
        planes.append((poses[:,:3]@n.T-part['support']-radius).max(1))
    approx=np.min(planes,axis=0)*1000
    exact=[]
    for p in poses:
        data.qpos[address:address+7]=p[[0,1,2,6,3,4,5]]
        mj.mj_kinematics(model,data)
        exact.append(1000*min(mj.mj_geomDistance(model,data,g,cube,.25,None) for g in geoms))
    exact=np.array(exact)
    assert np.max(approx-exact)<.02
    results.append(dict(seed=raw['seed'],samples=len(poses),median_error_mm=float(np.median(exact-approx)),
        thresholds=[dict(mm=t,actual=int((exact<t).sum()),flagged=int((approx<t).sum()),
                         missed=int(((exact<t)&(approx>=t)).sum()),
                         extra=int(((exact>=t)&(approx<t)).sum())) for t in [4,10]]))
(folder/'两档训练间隙近似复核.json').write_text(json.dumps(results,indent=2))
