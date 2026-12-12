"""Separate center translation and reorientation in brief approaches to the fixed housing."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from palm_mesh_review import fixed_geometry


def evaluate(path, dest, success_reference=None):
    model,data,geoms,cube,adr=fixed_geometry()
    def distances(xyz,quat):
        data.qpos[adr:adr+3]=xyz
        data.qpos[adr+3:adr+7]=quat[[3,0,1,2]]
        mj.mj_kinematics(model,data)
        return [1000*mj.mj_geomDistance(model,data,g,cube,.25,None) for g in geoms]
    with np.load(path) as archive:
        poses,arms,trials,seed=[archive[k] for k in ('pose','arms','trials','seed')]
        if success_reference is None:
            lengths=np.full(len(arms),len(poses))
            status=np.repeat('passed',len(arms))
            success_reference=path.with_name(path.stem+'_clearance.json')
        else:
            lengths=archive['steps']
            status=np.where(archive['passed'],'passed',np.where(archive['dropped'],'dropped','intact_failed'))
    previous=json.loads(success_reference.read_text())
    expected=dict(zip(zip(previous['arms'],previous['trials']),previous['minimum_mm']))
    assert {(str(a),int(t)) for a,t,k in zip(arms,trials,status) if k=='passed'}==set(expected)
    assert int(seed)==previous['seed'] and ((lengths>0)&(lengths<=len(poses))).all()
    rows=[]
    gaps=np.full((*poses.shape[:2],2),np.nan,dtype=np.float32)
    for j,(arm,trial) in enumerate(zip(arms,trials)):
        pose=poses[:lengths[j],j]
        g=gaps[:lengths[j],j]
        for i,p in enumerate(pose):
            g[i]=distances(p[:3],p[3:])
        nearest=g.min(1)
        if status[j]=='passed':
            np.testing.assert_allclose(nearest.min(),expected[str(arm),int(trial)],atol=.0001)
        near_ticks=np.flatnonzero(nearest<=1.)+1
        events=[]
        # One approach per excursion. Re-arm once the block clears 2 mm.
        armed=False
        for i,gap in enumerate(nearest):
            if gap>2:
                armed=True
            if not (armed and gap<=1):
                continue
            armed=False
            if i<10 or nearest[i-10]<=2:
                continue
            before,after=pose[i-10],pose[i]
            old=float(nearest[i-10])
            new=float(gap)
            new_center=min(distances(after[:3],before[3:]))
            new_angle=min(distances(before[:3],after[3:]))
            # Split the interaction equally by averaging the two possible orders.
            shift=.5*((old-new_center)+(new_angle-new))
            turn=.5*((old-new_angle)+(new_center-new))
            np.testing.assert_allclose(shift+turn,old-new,atol=.0001)
            events.append(dict(tick=i+1,lead_gap_mm=old,gap_mm=new,center_closing_mm=shift,
                               rotation_closing_mm=turn,nearest=int(g[i].argmin()),
                               displacement_mm=((after[:3]-before[:3])*1000).tolist()))
        rows.append(dict(arm=str(arm),trial=int(trial),status=str(status[j]),live_frames=int(lengths[j]),
                         first_near_tick=int(near_ticks[0]) if len(near_ticks) else -1,frames_near=(g<=1).sum(0).tolist(),
                         any_near_frames=int((nearest<=1).sum()),events=events))
    np.savez_compressed(dest/(path.stem+'_gaps.npz'),gap_mm=gaps,trials=trials,arms=arms,seed=seed)
    out=dict(source=path.name,seed=int(seed),frames=len(poses),parts=['palm','camera housing'],rows=rows)
    (dest/(path.stem+'_approaches.json')).write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output_dir',type=Path)
    p.add_argument('inputs',type=Path,nargs='+')
    p.add_argument('--reference-dir',type=Path)
    a=p.parse_args()
    for path in a.inputs:
        reference=None
        if a.reference_dir:
            reference=a.reference_dir/(path.stem.removesuffix('_preterminal')+'_successful_poses_clearance.json')
        evaluate(path,a.output_dir,reference)
