"""Measure near-palm duration and the rotation accumulated away, in all strict minute successes."""
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from palm_mesh_review import fixed_geometry

def replay(path):
    archive=path.with_name(path.stem+'_successful_poses.npz')
    audit=json.loads(archive.with_name(archive.stem+'_clearance.json').read_text())
    report=json.loads(path.read_text())
    records={r['condition']:r for r in report['rows']}
    model,data,geoms,cube,adr=fixed_geometry()
    with np.load(archive) as z:
        pose,arms,trials=z['pose'],z['arms'],z['trials']
        assert int(z['seed'])==report['seed']==audit['seed']
    np.testing.assert_array_equal(arms,audit['arms'])
    np.testing.assert_array_equal(trials,audit['trials'])
    rows=[]
    for i,(arm,trial) in enumerate(zip(arms,trials,strict=True)):
        record=records[arm]
        assert record['passed'][trial]
        p=pose[:,i]
        q=Rotation.from_quat(np.vstack(([0,0,0,1],p[:,3:])))
        net=(q[1:]*q[:-1].inv()).as_rotvec()[:,0]/(2*np.pi)
        np.testing.assert_allclose(net.sum(),record['turns'][trial],atol=.002)
        gap=np.empty(3000)
        for t,s in enumerate(p):
            data.qpos[adr:adr+7]=s[[0,1,2,6,3,4,5]]
            mj.mj_kinematics(model,data)
            gap[t]=min(mj.mj_geomDistance(model,data,g,cube,.25,None) for g in geoms)*1000
        np.testing.assert_allclose(gap.min(),audit['minimum_mm'][i],atol=1e-5)
        near=gap<=1.
        assert near.sum()==sum(audit['near_ticks_per_bin'][i])
        edges=np.flatnonzero(np.diff(np.r_[0,near,0].astype(int))).reshape(-1,2)
        # Attribute a step to the clear interval only when both endpoints were measured clear.
        clear_steps=(~near)&np.r_[False,~near[:-1]]
        rows.append(dict(seed=report['seed'],arm=str(arm),trial=int(trial),turns=float(net.sum()),
            near_seconds=float(near.sum()*.02),near_longest=float(max((b-a for a,b in edges),default=0)*.02),
            clear_net_turns=float(net[clear_steps].sum()),deep_seconds=float(np.sum(gap<=0)*.02)))
    return rows

def main():
    rows=sum([replay(folder.parent/'第二十八轮'/f'fusion_guardmaterial28_{lab}.json') for lab in 'AB'],[])
    stats={}
    for arm in sorted({r['arm'] for r in rows}):
        group=[r for r in rows if r['arm']==arm]
        stats[arm]=dict(successes=len(group),ever_near=sum(r['near_seconds']>0 for r in group),
            near_total_s_q25_median_q75=np.quantile([r['near_seconds'] for r in group],[.25,.5,.75]).tolist(),
            near_longest_s_median=float(np.median([r['near_longest'] for r in group])),
            at_least_30s_near=sum(r['near_seconds']>=30 for r in group),
            median_net_turns_clear=float(np.median([r['clear_net_turns'] for r in group])),
            median_net_turns_total=float(np.median([r['turns'] for r in group])))
    out=folder/'整分钟成功回合近掌时长.json'
    temp=out.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(summary=stats,rows=rows),indent=2,allow_nan=False))
    temp.replace(out)
    print(stats,flush=True)
if __name__=='__main__':
    main()
