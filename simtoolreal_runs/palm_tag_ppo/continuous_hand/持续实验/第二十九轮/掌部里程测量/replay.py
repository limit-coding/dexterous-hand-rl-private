"""Estimate axial rotation from palm-camera fixes only, then score against the original trace."""
from pathlib import Path
import json
import subprocess
import sys
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

folder=Path(__file__).resolve().parent
root=folder.parents[2]
sys.path.insert(0,str(root.parent))
from camera import PalmCamera

seeds={'A':497612,'B':821374}
N=16
def write(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)
def interval_x(quat):
    q=Rotation.from_quat(quat)
    return (q[1:]*q[:-1].inv()).as_rotvec()[:,0]/(2*np.pi)
def load(lab):
    stem=f'fusion_guardmaterial28_{lab}'
    src=folder.parents[1]/'第二十八轮'
    report=json.loads((src/(stem+'.json')).read_text())
    row=next(r for r in report['rows'] if r['condition']=='guard_scan')
    assert report['seed']==seeds[lab] and report['steps']==3000
    local=folder.parent/'连续拨动回放'/(stem+'_successful_replay.npz')
    if not local.exists():
        subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=9 -o BatchMode=yes',
          '3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'+local.name,str(local.parent)+'/'],check=True,timeout=210)
    with np.load(local) as z:
        ids=z['trials']
        np.testing.assert_array_equal(np.flatnonzero(row['passed']),ids)
        assert int(z['seed'])==seeds[lab] and (z['arms']=='guard_scan').all()
        pick=np.random.default_rng(np.random.SeedSequence([seeds[lab],317264])).choice(len(ids),min(N,len(ids)),replace=False)
        p,j=z['pose'][:,pick],z['joints'][:,pick]
    return ids[pick],p,j,np.asarray(row['turns'])[ids[pick]]
def run(lab):
    ids,poses,joints,net=load(lab)
    cam=PalmCamera(root.parents[2]/'simtoolreal/assets/gmh15',root.parents[2]/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json')
    camid=cam.model.camera('palm_camera').id
    rows=[]
    ticks=np.arange(5,3001,5)
    for col,tid in enumerate(ids):
        p=poses[:,col]
        cumulative=np.r_[0.,np.cumsum(interval_x(np.vstack([[0.,0.,0.,1.],p[:,3:]])))]
        np.testing.assert_allclose(cumulative[-1],net[col],atol=.002)
        fixed=[]; coords=[]
        for t in ticks:
            frame=cam.rgb(joints[t-1,col],p[t-1,:3],p[t-1,3:])
            cam.cam_pos=cam.data.cam_xpos[camid].copy()
            cam.cam_rot=cam.data.cam_xmat[camid].reshape(3,3)@np.diag([1.,-1.,-1.])
            pose,_=cam.estimate(frame)
            if pose is not None:
                fixed.append(t)
                coords.append(pose)
        valid=np.isin(ticks,fixed)
        segments=np.flatnonzero(np.diff(np.r_[False,~valid,False].astype(int))).reshape(-1,2)
        row=dict(trial=int(tid),valid=len(fixed),frames=len(ticks),actual_turns=float(cumulative[-1]),
                 longest_blind_s=float((segments[:,1]-segments[:,0]).max()*.1) if len(segments) else 0.)
        if len(fixed)>=2:
            f=np.array(fixed)
            measured=interval_x(np.array(coords)[:,3:])
            ideal=interval_x(p[f-1,3:])
            gaps=np.diff(cumulative[f])
            truth=cumulative[f[-1]]-cumulative[f[0]]
            row.update(first_s=float(f[0]*.02),last_s=float(f[-1]*.02),covered_truth=float(truth),
                       measured=float(measured.sum()),same_times_ideal=float(ideal.sum()),
                       measured_minus_covered=float(measured.sum()-truth),measured_minus_60s=float(measured.sum()-cumulative[-1]),
                       max_abs_unseen_turns=float(np.max(np.abs(gaps))),half_turn_intervals=int((abs(gaps)>.5).sum()),
                       worst_interval_error=float(abs(measured-gaps).max()),
                       first_to_last_fix_error_deg=float(np.median(np.degrees((Rotation.from_quat(np.array(coords)[:,3:]).inv()*Rotation.from_quat(p[f-1,3:])).magnitude()))))
        rows.append(row)
    cam.renderer.close()
    write(folder/f'掌部转量_{lab}.json',dict(seed=seeds[lab],rows=rows))
def summarize():
    batches=[json.loads((folder/f'掌部转量_{lab}.json').read_text()) for lab in 'AB']
    allrows=sum([b['rows'] for b in batches],[])
    rows=[r for r in allrows if 'measured' in r]
    out=dict(seeds=list(seeds.values()),n=len(allrows),scorable=len(rows),
        tag_frames=sum(r['valid'] for r in allrows),all_frames=sum(r['frames'] for r in allrows),
        median_fix_coverage=float(np.median([r['valid']/r['frames'] for r in allrows])),
        max_blind_s=max(r['longest_blind_s'] for r in allrows),
        full_60s_mae=float(np.mean([abs(r['measured_minus_60s']) for r in rows])),
        covered_mae=float(np.mean([abs(r['measured_minus_covered']) for r in rows])),
        frames_only_mae=float(np.mean([abs(r['measured']-r['same_times_ideal']) for r in rows])),
        sampling_only_mae=float(np.mean([abs(r['same_times_ideal']-r['covered_truth']) for r in rows])),
        full_60s_within_quarter_turn=sum(abs(r['measured_minus_60s'])<=.25 for r in rows),
        full_60s_within_half_turn=sum(abs(r['measured_minus_60s'])<=.5 for r in rows),
        trials_with_half_turn_gap=sum(r['half_turn_intervals']>0 for r in rows),by_seed=[
            dict(seed=b['seed'],n=len(b['rows']),covered_mae=float(np.mean([abs(r['measured_minus_covered']) for r in b['rows'] if 'measured' in r]))) for b in batches])
    write(folder/'掌部转量两批.json',out)
if __name__=='__main__':
    cv2.setNumThreads(1)
    for lab in 'AB':
        while not (folder/f'掌部转量_{lab}.json').is_file():
            try:
                if (folder.parents[1]/'第二十八轮'/f'fusion_guardmaterial28_{lab}.json').is_file():
                    run(lab)
            except subprocess.SubprocessError as exc:
                print(exc,flush=True)
            if not (folder/f'掌部转量_{lab}.json').is_file():
                time.sleep(45)
    summarize()
