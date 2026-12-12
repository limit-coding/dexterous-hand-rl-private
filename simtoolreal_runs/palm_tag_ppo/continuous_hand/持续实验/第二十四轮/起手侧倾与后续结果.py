"""Tabulate future outcomes on original lanes still live at each fixed landmark."""
import json
import sys
import mujoco
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

folder = Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from palm_mesh_review import fixed_geometry
model, data, geoms, cube, address = fixed_geometry()
table = []
for label in 'AB':
    stem = 'fusion_fixturelong20_'+label
    past = folder.parent/'第二十轮'
    final = json.loads((past/(stem+'_180s.json')).read_text())
    gap = json.loads((past/(stem+'_successful_poses_clearance.json')).read_text())
    with np.load(folder.parent/'第二十三轮'/(stem+'_first10.npz')) as z:
        pose,layout,arms,seed = z['pose'],z['layout'],z['arms'],int(z['seed'])
    assert seed==final['seed']==gap['seed']
    np.testing.assert_array_equal(layout,final['layout'])
    for arm,ids in zip(arms,layout,strict=True):
        q = pose[:,ids,3:]
        face = Rotation.from_quat(q.reshape(-1,4)).apply([1.,0.,0.]).reshape(500,len(ids),3)
        tilt = np.rad2deg(np.arctan2(np.linalg.norm(face[:,:,1:],axis=2),face[:,:,0]))
        drop = np.array(final['first_drop'])[ids]
        end = np.array(final['first_end'])[ids]
        passed = np.array(final['minutes'][-1]['cumulative_passed'])[ids]
        lane = np.array(gap['arms'])==arm
        good = np.zeros(len(ids),bool)
        good[np.array(gap['trials'])[lane]]=np.array(gap['minimum_mm'])[lane]>1.
        first_near = np.full(len(ids),-1)
        for i,lane_id in enumerate(ids):
            upto = min(500,end[i]-1) if end[i]>=0 else 500
            for t,state in enumerate(pose[:upto,lane_id],1):
                data.qpos[address:address+7]=state[[0,1,2,6,3,4,5]]
                mujoco.mj_kinematics(model,data)
                if any(mujoco.mj_geomDistance(model,data,g,cube,.25,None)<=.001 for g in geoms):
                    first_near[i]=t
                    break
        stored=np.asarray(gap['first_near_tick'])[lane]
        np.testing.assert_array_equal(first_near[np.asarray(gap['trials'])[lane]],np.where((stored>0)&(stored<=500),stored,-1))
        for tick in [210,300,500]:
            live = (end<0)|(end>tick)
            excursion = tilt[:tick].max(axis=0)>30
            assert not np.any(live & (drop>=0) & (drop<=tick))
            for high in [False,True]:
                mask = live & (excursion==high)
                table.append(dict(seed=seed,arm=str(arm),seconds=tick/50,over30=high,alive=int(mask.sum()),
                                  previously_ended=int((~live).sum()),
                                  still_clear=int((mask & ((first_near<0)|(first_near>tick))).sum()),
                                  new_near_by_10s=int((mask & (first_near>tick)).sum()),
                                  later_dropped=int((mask & (drop>tick)).sum()),
                                  passed_180=int((mask & passed).sum()),clear_passed=int((mask & good).sum())))
pooled = []
for arm in ['parent_scan','fixture_scan']:
    for tick in [4.2,6.,10.]:
        for high in [False,True]:
            cells=[r for r in table if (r['arm'],r['seconds'],r['over30'])==(arm,tick,high)]
            assert len(cells)==2
            pooled.append(dict(arm=arm,seconds=tick,over30=high,
                **{k:sum(c[k] for c in cells) for k in ['alive','previously_ended','still_clear','new_near_by_10s','later_dropped','passed_180','clear_passed']}))
dest=folder/'起手侧倾与后续结果.json'
dest.write_text(json.dumps(dict(by_seed=table,pooled=pooled),indent=2,allow_nan=False))
for row in pooled[6:]:
    print(row)
