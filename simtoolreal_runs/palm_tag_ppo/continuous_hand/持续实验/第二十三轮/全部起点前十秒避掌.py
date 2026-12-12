from pathlib import Path
import json
import subprocess
import sys
import time
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

folder=Path(__file__).resolve().parent
base=folder.parent/'第二十轮'
sys.path.insert(0,str(folder.parents[1]))
from palm_mesh_review import fixed_geometry
remote='simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand'


def audit(stem):
    endpoint=json.loads((base/(stem+'_180s.json')).read_text())
    gap=json.loads((base/(stem+'_successful_poses_clearance.json')).read_text())
    with np.load(folder/(stem+'_first10.npz')) as z:
        pose, layout, groups=z['pose'],z['layout'],z['arms'].tolist()
        assert int(z['seed'])==endpoint['seed']==gap['seed']
    np.testing.assert_array_equal(layout,endpoint['layout'])
    model,data,geoms,cube,addr=fixed_geometry()
    records=[]
    for arm,ids in zip(groups,layout):
        passed=np.asarray(endpoint['minutes'][-1]['cumulative_passed'])[ids]
        stop=np.asarray(endpoint['first_end'])[ids]
        lanes=np.array(gap['arms'])==arm
        winners=np.asarray(gap['trials'])[lanes]
        np.testing.assert_array_equal(np.sort(winners),np.flatnonzero(passed))
        clear=np.zeros(len(ids),bool)
        clear[winners]=np.asarray(gap['minimum_mm'])[lanes]>1.
        gates=[]
        near_ticks=[]
        for i,lane in enumerate(ids):
            t=int(stop[i])
            end=min(500,t-1) if t>=0 else 500
            state=pose[:end,lane]
            first=-1
            for tick,p in enumerate(state,1):
                data.qpos[addr:addr+7]=p[[0,1,2,6,3,4,5]]
                mujoco.mj_kinematics(model,data)
                if any(mujoco.mj_geomDistance(model,data,g,cube,.25,None)<=.001 for g in geoms):
                    first=tick
                    break
            near_ticks.append(first)
            stay=(end==500)
            if stay:
                q=Rotation.from_quat(np.vstack(([0.,0.,0.,1.],state[:,3:])))
                x=np.r_[0.,np.rad2deg((q[1:]*q[:-1].inv()).as_rotvec()[:,0]).cumsum()]
                progress=bool(np.min(x[100:]-x[:-100])>=15)
            else:
                progress=False
            gates.append(stay and progress and first<0)
        near_ticks=np.array(near_ticks)
        gates=np.array(gates)
        published=np.asarray(gap['first_near_tick'])[lanes]
        np.testing.assert_array_equal(np.where((published>0)&(published<=500),published,-1),near_ticks[winners])
        assert np.all(~clear|gates)
        records.append(dict(condition=arm,n=len(ids),early_qualified=int(gates.sum()),
                            qualified_180_and_clear=int(clear.sum()),passed_180=int(passed.sum()),
                            later_missed_rotation_or_ended=int((gates&~passed).sum()),
                            later_passed_rotation_but_near=int((gates&passed&~clear).sum()),
                            ever_near_before_10s=int((near_ticks>0).sum())))
    return dict(seed=endpoint['seed'],rows=records)


for suffix in 'AB':
    stem='fusion_fixturelong20_'+suffix
    dest=folder/(stem+'_全部起点核验.json')
    while not dest.exists():
        try:
            if (base/(stem+'_successful_poses_clearance.json')).exists():
                if not (folder/(stem+'_first10.npz')).exists():
                    command=(f'cd ~/{remote} && source surface19_src/env.sh && '
                             f'(test -s run/{stem}_first10.npz || python observer23_src/export_first10.py run/{stem})')
                    subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','3090',command],check=True,timeout=120)
                    subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',
                                    f'3090:{remote}/run/{stem}_first10.npz',str(folder)+'/'],check=True,timeout=120)
                dest.write_text(json.dumps(audit(stem),indent=2))
        except subprocess.SubprocessError as exc:
            print(exc,flush=True)
        if not dest.exists():
            time.sleep(35)
