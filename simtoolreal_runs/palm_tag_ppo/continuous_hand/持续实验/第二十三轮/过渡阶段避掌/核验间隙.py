"""Compare the training distance approximation against both meshes during the target interval."""
import json
from pathlib import Path
import sys
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
folder=Path(__file__).resolve().parents[1]
root=folder.parents[1]
sys.path.insert(0,str(root))
from palm_mesh_review import fixed_geometry

def check():
    bank=json.loads((folder.parent/'第十二轮/palm_fixed_planes12.json').read_text())['parts']
    model,data,geoms,cube,adr=fixed_geometry()
    result=[]
    for label in (618734,285641):
        path=folder.parent/'第十八轮'/f'fusion_spawnppo18_{label}_successful_poses.npz'
        with np.load(path) as z:
            samples=z['pose'][210:500:5,z['arms']=='update_12_scan'].reshape(-1,7)
        idx=np.random.default_rng(label).choice(len(samples),2048,replace=False)
        p=samples[idx]
        matrix=Rotation.from_quat(p[:,3:]).as_matrix()
        approx=[]
        for part in bank:
            normals=np.asarray(part['normals'])
            radius=.027*np.abs(np.einsum('ni,tij->tnj',normals,matrix)).sum(2)
            approx.append((p[:,:3]@normals.T-part['support']-radius).max(1))
        plane=1000*np.min(approx,axis=0)
        exact=[]
        for frame in p:
            data.qpos[adr:adr+7]=frame[[0,1,2,6,3,4,5]]
            mujoco.mj_kinematics(model,data)
            exact.append(1000*min(mujoco.mj_geomDistance(model,data,g,cube,.25,None) for g in geoms))
        exact=np.asarray(exact)
        assert np.max(plane-exact)<.02
        result.append(dict(seed=label,samples=len(exact),errors_mm=np.quantile(exact-plane,[0,.5,.95,1]).tolist(),
                    exact_below4=int((exact<4).sum()),plane_below4=int((plane<4).sum()),
                    false_alerts_at4=int(((plane<4)&(exact>=4)).sum()),missed_at4=int(((plane>=4)&(exact<4)).sum())))
    (folder/'过渡阶段的平面间隙核验.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':
    check()
