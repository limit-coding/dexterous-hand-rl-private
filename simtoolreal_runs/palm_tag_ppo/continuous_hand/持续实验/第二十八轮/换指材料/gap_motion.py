"""Separate translation and rotation contributions to loss of distance to the fixed palm mesh."""
import json
from pathlib import Path
import sys
import mujoco as mj
import numpy as np
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[2]))
from palm_mesh_review import fixed_geometry
model,data,geoms,cube,address=fixed_geometry()
assert model.mesh(int(model.geom_dataid[geoms[0]])).name=='right_palm_link'
def gap(center,xyzw):
    data.qpos[address:address+7]=np.r_[center,xyzw[[3,0,1,2]]]
    mj.mj_kinematics(model,data)
    return 1000*mj.mj_geomDistance(model,data,geoms[0],cube,.25,None)
def measure(labels):
    output={}
    for name in ['thumb_low_ring_high','thumb_high_ring_low']:
        batches=[]
        for lab in labels:
            with np.load(folder/f'首次近掌_{lab}_{name}.npz') as z:
                start,end,trials,ticks=z['start'],z['end'],z['trials'],z['ticks']
                assert len(trials)==len(np.unique(trials)) and np.all((ticks>210)&(ticks<=600))
            rows=[]
            for p,q in zip(start,end,strict=True):
                a,b=gap(p[:3],p[3:]),gap(q[:3],p[3:])
                c,d=gap(p[:3],q[3:]),gap(q[:3],q[3:])
                assert a>1 and d<=1
                trans=((a-b)+(c-d))/2
                rot=((a-c)+(b-d))/2
                np.testing.assert_allclose(trans+rot,a-d,atol=1e-9)
                rows.append([a,b,c,d,trans,rot])
            batches.append(np.asarray(rows))
        x=np.concatenate(batches)
        categories=lambda y: dict(translation_only=int(np.sum((y[:,1]<=1)&(y[:,2]>1))),
            rotation_only=int(np.sum((y[:,1]>1)&(y[:,2]<=1))),either_alone=int(np.sum((y[:,1]<=1)&(y[:,2]<=1))),
            neither_alone=int(np.sum((y[:,1]>1)&(y[:,2]>1))))
        assert sum(categories(x).values())==len(x)
        rng=np.random.default_rng(617384)
        differences=[y[:,4]-y[:,5] for y in batches]
        draw=sum(rng.choice(v,(10000,len(v))).sum(1) for v in differences)/len(x)
        output[name]=dict(n_by_seed=[len(y) for y in batches],by_seed=[categories(y) for y in batches],crossing=categories(x),
                mean_gap_start_mm=float(x[:,0].mean()),mean_gap_end_mm=float(x[:,3].mean()),
                mean_translation_mm=float(x[:,4].mean()),mean_rotation_mm=float(x[:,5].mean()),
                translation_minus_rotation_mm=float(np.mean(np.concatenate(differences))),
                ci_mm=np.quantile(draw,[.025,.975]).tolist())
    (folder/f'近掌位移和转角分解_{labels}.json').write_text(json.dumps(output,indent=2))
if __name__=='__main__':
    measure(sys.argv[1])
