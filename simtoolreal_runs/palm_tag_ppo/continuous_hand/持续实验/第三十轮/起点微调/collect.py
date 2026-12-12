"""Pair each held-out minute trial and check the entire initial hand geometry."""
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import time
from zipfile import BadZipFile
import mujoco as mj
import numpy as np

here=Path(__file__).resolve().parent
out=here.parent
sys.path.insert(0,str(here.parents[2]))
from pad_contact_review import geometry
from palm_mesh_review import analyze
from pad_clearance_compare import evaluate

design=json.loads((here/'frozen.json').read_text())
shifts=np.array(design['original'])+np.array([[0],[1],[-1]])*np.array(design['selected_delta_mm'])
names=['original','selected','reverse']
prefix='fusion_fixture30'
target=out/'起点微调两批.json'

def initial(path,n,seed):
    with np.load(path) as z:
        pose,joints=z['pose'],z['joints']
        assert int(z['seed'])==seed and pose.shape==(3,n,7)
        np.testing.assert_allclose(z['offset_xyz_mm'],shifts,atol=1e-8)
        np.testing.assert_allclose(z['jitter_m'],np.random.default_rng(seed).uniform(-.5,.5,(n,3))*.001,atol=1e-12)
        np.testing.assert_allclose(pose[:,:,:3]-pose[:1,:,:3],np.broadcast_to((shifts-shifts[:1])[:,None,:]*.001,(3,n,3)),atol=4e-8)
        np.testing.assert_array_equal(joints,np.broadcast_to(joints[0],joints.shape))
        np.testing.assert_array_equal(pose[:,:,3:],np.broadcast_to([0,0,0,1],pose[:,:,3:].shape))
    m,d,_,_,adr,cube,qa=geometry()
    ids=np.flatnonzero((m.geom_type==mj.mjtGeom.mjGEOM_MESH)&(m.geom_contype!=0))
    assert len(ids)==22
    distances=[]
    for body,finger in zip(pose,joints,strict=True):
        gaps=[]
        for p,f in zip(body,finger,strict=True):
            d.qpos[adr]=f
            d.qpos[qa:qa+7]=p[[0,1,2,6,3,4,5]]
            mj.mj_kinematics(m,d)
            gaps.append(1000*min(mj.mj_geomDistance(m,d,int(g),cube,.25,None) for g in ids))
        distances.append(float(np.min(gaps)))
    assert min(distances)>0
    return distances

def batch(lab,seed,n):
    stem=prefix+'_'+lab
    p=out/(stem+'.json')
    paths=[out/(stem+s) for s in ['_initial.npz','_gates.json','_successful_poses.npz']]
    if not p.is_file() or not all(path.is_file() for path in (paths[:1] if lab=='smoke' else paths)):
        return
    r=json.loads(p.read_text())
    assert r['seed']==seed and r['n']==n and r['readback_envs']==[n]*3 and r['radius_mm']==.5
    assert r['steps']==(650 if lab=='smoke' else 3000)
    assert r['fixture_design_sha256']==hashlib.sha256((here/'frozen.json').read_bytes()).hexdigest()
    assert r['checkpoint_sha256']==design['model_sha']
    assert [v['condition'] for v in r['rows']]==names
    for row,shift in zip(r['rows'],shifts,strict=True):
        np.testing.assert_allclose(row['shift_mm'],shift)
        assert row['pad_mu_by_finger']==[.65,.5,.5,.35,.5] and row['finger_lag_ms']==[0,80,60,40,20]
    minimum=initial(paths[0],n,seed)
    if lab=='smoke':
        return dict(seed=seed,n=n,min_start_mm=minimum)
    c=paths[2].with_name(paths[2].stem+'_clearance.json')
    if not c.exists():
        analyze(paths[2])
    g=json.loads(paths[1].read_text())
    assert g['seed']==seed
    arms=[]
    for gate,row in zip(g['rows'],r['rows'],strict=True):
        assert gate['condition']==row['condition'] and not any(row['invalid'])
        end,slow=(np.array(gate[k]) for k in ['first_drop_tick','first_slow_end_tick'])
        success=(end>3000)&(slow>3000)&(np.array(row['turns'])>=6)&(np.array(row['last10'])>=1)
        np.testing.assert_array_equal(success,row['passed'])
        arms.append(dict(passed=success,dropped=end<=3000,first_4s=(end>210)&(slow>210),turns=np.array(row['turns'])))
    return dict(seed=seed,arms=arms,min_start_mm=minimum)
def run():
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=8 -o BatchMode=yes',
        *['--include='+prefix+x for x in ['*.json','*_initial.npz','*_successful_poses.npz']],
        '--exclude=*','3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(out)+'/'],check=True,timeout=210)
    smoke=batch('smoke',415732,12)
    batches=[batch(l,s,128) for l,s in zip('AB',design['test_seeds'],strict=True)]
    if not smoke or not all(batches):
        return
    paths=[out/(prefix+'_'+l+'.json') for l in 'AB']
    rng=np.random.default_rng(746128)
    comparisons=[(0,1),(2,1),(0,2)]
    summary=dict(names=names,seeds=design['test_seeds'],primary=design['primary'],smoke=smoke,starts_per_arm=256,
        min_start_mm=[b['min_start_mm'] for b in batches],metrics={},clearance=evaluate(paths,names,[(names[i],names[j]) for i,j in comparisons]))
    for key in batches[0]['arms'][0]:
        v=[np.stack([arm[key] for arm in b['arms']]).astype(float) for b in batches]
        pairs=[]
        for i,j in comparisons:
            delta=[x[j]-x[i] for x in v]
            draw=sum(rng.choice(x,(12000,len(x))).mean(1) for x in delta)/2
            pairs.append(dict(left=names[i],right=names[j],difference=float(np.mean(delta)),ci=np.quantile(draw,[.025,.975]).tolist()))
        summary['metrics'][key]=dict(by_seed=[(x.mean(1) if key=='turns' else x.sum(1).astype(int)).tolist() for x in v],comparisons=pairs)
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(summary,indent=2,allow_nan=False))
    tmp.replace(target)
if __name__=='__main__':
    while not target.exists():
        try:
            run()
        except (subprocess.SubprocessError, EOFError, BadZipFile, json.JSONDecodeError) as exc:
            print(exc,flush=True)
        if not target.exists():
            time.sleep(40)
