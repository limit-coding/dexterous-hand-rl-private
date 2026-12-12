"""Check all samples before the first physical drop for proximity to palm and camera."""
import json
from pathlib import Path
import sys
import mujoco as mj
import numpy as np

folder=Path(__file__).resolve().parents[1]
root=folder.parents[1]
sys.path.insert(0,str(root))
from palm_mesh_review import fixed_geometry

def review(base):
    model,data,parts,cube,adr=fixed_geometry()
    with np.load(base.with_name(base.name+'_startup.npz')) as z:
        pose=z['pose'][:,1];drop=z['drop'][:,1];seed=int(z['seed'])
    with np.load(base.with_name(base.name+'_initial.npz')) as z:
        assert int(z['seed'])==seed
        first=z['pose'][1]
    tick=np.where(drop.any(0),drop.argmax(0)+1,-1)
    # Include release t=0; exclude the first reported drop and any reset following it.
    sequence=np.concatenate((first[None],pose))
    gaps=np.full(sequence.shape[:2],np.nan)
    for t,frame in enumerate(sequence):
        ids=np.flatnonzero((tick<0)|(t<tick))
        for i in ids:
            data.qpos[adr:adr+7]=frame[i,[0,1,2,6,3,4,5]]
            mj.mj_kinematics(model,data)
            gaps[t,i]=1000*min(mj.mj_geomDistance(model,data,g,cube,.25,None) for g in parts)
    closest=np.nanmin(gaps,axis=0)
    min_t=np.nanargmin(gaps,axis=0)
    assert np.all((tick<0)|(min_t<tick))
    result={}
    for label,mask in [('dropped',tick>0),('held',tick<0)]:
        d=closest[mask]
        result[label]=dict(n=int(mask.sum()),within_one_mm=int((d<=1).sum()),intersect=int((d<=0).sum()),
                           quantile_minimum_gap_mm=np.quantile(d,[.1,.5,.9]).tolist())
    return dict(seed=seed,window_s=4.2,condition='free_1',groups=result)
if __name__=='__main__':
    bases=[folder/f'fusion_warning19_{s}' for s in (815349,432685)]
    rows=[review(base) for base in bases]
    out=folder/'独立预警回合早掉前掌面距离.json'
    out.write_text(json.dumps(rows,indent=2))
    print(rows)
