"""Verify spawn poses, report all starts and repeat comparisons on initially clear matched triplets."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from zipfile import BadZipFile
import mujoco as mj
import numpy as np

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder.parents[1]))
sys.path.insert(0, str(folder / '初始朝向'))
from angles import NAMES, quaternions
from pad_contact_review import geometry
from palm_mesh_review import analyze

remote = '3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
seeds = [589173, 817569]
baseline = '44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'

def save(path, data):
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)

def check_initial(path, seed, n):
    dest = path.with_name(path.stem + '_mesh.json')
    with np.load(path) as z:
        pose, joints = z['pose'], z['joints']
        assert int(z['seed']) == seed and pose.shape == (3,n,7) and joints.shape == (3,n,15)
        np.testing.assert_array_equal(joints, np.broadcast_to(joints[0], joints.shape))
        np.testing.assert_array_equal(pose[:,:,:3], np.broadcast_to(pose[0,:,:3], pose[:,:,:3].shape))
        np.testing.assert_allclose(pose[:,:,3:], quaternions(seed,n), atol=1e-7)
        np.testing.assert_allclose(z['offset_xyz_mm'], np.tile([-.6,6.6,5.1],(3,1)), atol=1e-8)
        np.testing.assert_allclose(z['jitter_m'], np.random.default_rng(seed).uniform(-.5,.5,(n,3))*.001, atol=1e-12)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if dest.exists():
        cached = json.loads(dest.read_text())
        assert cached['sha256'] == sha
        return np.array(cached['min_by_start_mm'])
    model, data, _, _, adr, cube, address = geometry()
    bodies = np.flatnonzero((model.geom_type==mj.mjtGeom.mjGEOM_MESH) & (model.geom_contype!=0))
    assert len(bodies)==22
    gap = np.empty((3,n))
    for a, (states, fingers) in enumerate(zip(pose, joints, strict=True)):
        for b, (p, h) in enumerate(zip(states, fingers, strict=True)):
            data.qpos[adr] = h
            data.qpos[address:address+7] = p[[0,1,2,6,3,4,5]]
            mj.mj_kinematics(model,data)
            gap[a,b] = 1000 * min(mj.mj_geomDistance(model,data,int(g),cube,.25,None) for g in bodies)
    save(dest,dict(seed=seed,sha256=sha,min_by_start_mm=gap.tolist(),intersects=(gap<0).sum(1).tolist(),
                   minimum_mm=gap.min(1).tolist()))
    return gap

def batch(stem, seed, gap):
    data = json.loads(stem.read_text())
    gate = json.loads(stem.with_name(stem.stem+'_gates.json').read_text())
    geo = json.loads(stem.with_name(stem.stem+'_successful_poses_clearance.json').read_text())
    assert data['seed']==gate['seed']==geo['seed']==seed and data['n']==128 and data['steps']==3000
    assert data['checkpoint_sha256']==baseline and data['max_phase_step_error']<1e-5
    outcomes = []
    for i, (r,g,name) in enumerate(zip(data['rows'],gate['rows'],NAMES,strict=True)):
        assert r['condition']==g['condition']==name and r['initial_rot_deg']==i
        assert r['rate_factor']==1. and r['pad_mu']==.5 and r['palm_mu']==.1
        assert r['finger_lag_ms']==[0,80,60,40,20] and not any(r['invalid'])
        drop, slow = np.array(g['first_drop_tick']), np.array(g['first_slow_end_tick'])
        passed = (drop>3000)&(slow>3000)&(np.asarray(r['turns'])>=6)&(np.asarray(r['last10'])>=1)
        np.testing.assert_array_equal(passed,r['passed'])
        chosen = np.asarray(geo['arms'])==name
        ids = np.asarray(geo['trials'],int)[chosen]
        np.testing.assert_array_equal(np.sort(ids),np.flatnonzero(passed))
        clear = np.zeros_like(passed)
        clear[ids] = np.asarray(geo['minimum_mm'])[chosen]>1.
        outcomes.append(dict(passed=passed,strict_clear=clear,dropped=drop<=3000,
                             entry4=(drop>210)&(slow>210),entry12=(drop>600)&(slow>600)))
    return outcomes, np.all(gap>0,axis=0)

def collect():
    include = ['*.json','*_initial.npz','*_successful_poses.npz']
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=8 -o BatchMode=yes',
                    *['--include=fusion_orient28'+p for p in include],'--exclude=*',remote,str(folder)+'/'],
                   check=True, timeout=240)
    batches = []
    for lab, seed, n in zip(['smoke','A','B'],[498315,*seeds],[6,128,128],strict=True):
        stem = folder/f'fusion_orient28_{lab}.json'
        initial = stem.with_name(stem.stem+'_initial.npz')
        if not initial.exists():
            continue
        gap = check_initial(initial, seed, n)
        arc = stem.with_name(stem.stem+'_successful_poses.npz')
        if arc.exists() and not arc.with_name(arc.stem+'_clearance.json').exists():
            analyze(arc)
        if lab!='smoke' and stem.with_name(stem.stem+'_gates.json').exists() and arc.with_name(arc.stem+'_clearance.json').exists():
            batches.append(batch(stem,seed,gap))
    if len(batches)!=2:
        return
    rng = np.random.default_rng(476315)
    views = {}
    for name in ['all','all_three_clear_at_start']:
        rows = {}
        for metric in batches[0][0][0]:
            arrays = [np.stack([r[metric] for r in rs]).astype(int)[:, clear if name!='all' else np.ones_like(clear)] for rs,clear in batches]
            contrasts = []
            for i in [1,2]:
                d = [a[i]-a[0] for a in arrays]
                draw = sum(rng.choice(x,(12000,len(x))).sum(1) for x in d)/sum(map(len,d))
                contrasts.append(dict(degrees=i,diff_pp=float(np.mean(np.concatenate(d))*100),
                                      ci_pp=(np.quantile(draw,[.025,.975])*100).tolist()))
            rows[metric] = dict(by_seed=[a.sum(1).tolist() for a in arrays],n_by_seed=[a.shape[1] for a in arrays],contrasts=contrasts)
        views[name] = rows
    save(folder/'朝向误差两批.json',dict(conditions=NAMES,seeds=seeds,populations=views))

if __name__=='__main__':
    while not (folder/'朝向误差两批.json').exists():
        try:
            collect()
        except (subprocess.SubprocessError, EOFError, BadZipFile, json.JSONDecodeError) as e:
            print(e,flush=True)
        time.sleep(45)
