"""Audit both matched trials, reconstruct their endpoints, and report paired differences."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from zipfile import BadZipFile
import mujoco as mj
import numpy as np

folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from palm_mesh_review import analyze
from pad_clearance_compare import evaluate
from pad_contact_review import geometry

sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
specs={
    'window31':dict(names=['untouched','sham','off_start','off_after_hold','off_after_first','off_after_handoff'],seeds=[247963,683951],
        comparisons=[(4,5),(2,3),(3,4),(5,1),(2,1),(0,1)],n=96,out='分时撤去支撑两批.json',primary='availability from 4.2 to 10 seconds: off_after_handoff minus off_after_first'),
    'friction31':dict(names=['stock','dual_normal','normal_only','unsupported'],seeds=[569381,739214],comparisons=[(1,2),(3,2),(0,1),(1,3)],n=128,out='分离掌面摩擦两批.json',
        primary='normal_only minus dual_normal, strict minute'),
    'preshape31':dict(names=['original','closer','wider'],seeds=[824173,397561],comparisons=[(0,1),(2,1),(0,2)],n=128,out='初始手指预形两批.json',
        primary='closer minus original, strict minute')}
warm='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'

def init(stem,kind,r):
    with np.load(folder/(stem+'_initial.npz')) as z:
        j,pose,ids=z['joints'],z['pose'],z['layout']
        n=r['n']
        assert int(z['seed'])==r['seed'] and len(j)==len(r['rows'])
        np.testing.assert_array_equal(pose,np.broadcast_to(pose[0],pose.shape))
        np.testing.assert_allclose(z['jitter_m'],np.random.default_rng(r['seed']).uniform(-.5,.5,(n,3))*.001,atol=1e-12)
    if kind=='window31':
        np.testing.assert_array_equal(j,np.broadcast_to(j[0],j.shape))
        np.testing.assert_array_equal(np.load(folder/(stem+'_support_mask.npy'))[ids],np.broadcast_to(np.arange(6)[:,None]==2,ids.shape))
        onset=[None,None,0,30,210,500]
        assert r['removal_tick']==onset and all(r['filter_probe'].values())
        assert [v['after_tick'] for v in r['filter_audit']]==[0,30,210,500]
        for record in r['filter_audit']:
            np.testing.assert_array_equal(record['disabled_counts'],[n*int(t is not None and record['after_tick']>=t) for t in onset])
        return None
    if kind=='friction31':
        np.testing.assert_array_equal(j,np.broadcast_to(j[0],j.shape))
        np.testing.assert_array_equal(np.load(folder/(stem+'_modes.npy'))[ids],np.broadcast_to(np.arange(4)[:,None],ids.shape))
        assert r['cube_shapes']==[1,2,2,2]
        coupon=folder/'分离掌面摩擦/fusion_friction31_coupon.json'
        assert r['verified_coupon_sha256']==sha(coupon) and all(json.loads(coupon.read_text())['checks'].values())
        dyn=np.asarray(r['mass_inertia_com'])
        np.testing.assert_allclose(dyn,np.broadcast_to(dyn[0],dyn.shape),rtol=.0002,atol=2e-8)
        for i,row in enumerate(r['rows']):
            assert row['palm_mu']==(0. if i==2 else .1) and row['cube_mu_at_fingers']==.8
            assert row['cube_mu_at_palm']==[.8,.8,0.,None][i] and row['palm_support']==(i!=3)
        ground=json.loads((folder/(stem+'_ground.json')).read_text())
        assert ground['seed']==r['seed'] and min(ground['floor_clearance_lower_bound_mm'])>2
        return ground
    design=folder/'初始手指预形/frozen.json'
    d=json.loads(design.read_text())
    assert r['design_sha256']==sha(design)
    np.testing.assert_allclose(j,np.broadcast_to(np.array([v['joints'] for v in d['rows']])[:,None,:],j.shape),atol=2e-6)
    motors=np.load(folder/(stem+'_closure.npy'))[ids]
    np.testing.assert_allclose(motors,np.broadcast_to(np.array(r['start_closures'])[:,None,:],motors.shape))
    m,data,pads,_,adr,cube,qa=geometry()
    meshes=np.flatnonzero((m.geom_type==mj.mjtGeom.mjGEOM_MESH)&(m.geom_contype!=0))
    assert len(meshes)==22
    gaps=np.empty((len(j),n,len(meshes)))
    for a in range(len(j)):
        for i,s in enumerate(pose[a]):
            data.qpos[adr]=j[a,i]
            data.qpos[qa:qa+7]=s[[0,1,2,6,3,4,5]]
            mj.mj_kinematics(m,data)
            gaps[a,i]=[1000*mj.mj_geomDistance(m,data,int(g),cube,.25,None) for g in meshes]
    assert np.all(gaps>0)
    ix=[np.flatnonzero(meshes==p).item() for p in pads]
    return dict(minimum_mm=gaps.min((1,2)).tolist(),median_pad_gap_mm=np.median(gaps[:,:,ix],axis=1).tolist())

def batch(kind,spec,lab,seed):
    stem='fusion_'+kind+'_'+lab
    path=folder/(stem+'.json')
    arc=folder/(stem+'_successful_poses.npz')
    gp=folder/(stem+'_gates.json')
    if not all(p.exists() for p in [path,arc,gp]):return
    r=json.loads(path.read_text())
    assert (r['seed'],r['steps'],r['n'])==(seed,3000,spec['n'])
    assert r['checkpoint_sha256']==warm and r['readback_envs']==[r['n']]*len(r['rows']) and r['radius_mm']==.5
    if kind=='friction31' and not (folder/(stem+'_ground.json')).is_file():return
    initial=init(stem,kind,r)
    if not arc.with_name(arc.stem+'_clearance.json').exists():analyze(arc)
    g=json.loads(gp.read_text())
    assert g['seed']==seed
    arms=[]
    for name,row,gate in zip(spec['names'],r['rows'],g['rows'],strict=True):
        assert name==row['condition']==gate['condition'] and not any(row['invalid']) and row['hold_ticks']==30
        assert row['finger_lag_ms']==[0,80,60,40,20] and row['pad_mu_by_finger']==[.65,.5,.5,.35,.5]
        drop,slow=(np.array(gate[k]) for k in ['first_drop_tick','first_slow_end_tick'])
        active=np.minimum(drop,slow)
        passed=(active>3000)&(np.array(row['turns'])>=6)&(np.array(row['last10'])>=1)
        np.testing.assert_array_equal(row['passed'],passed)
        arms.append(dict(passed=passed,dropped=drop<=3000,entry4p2=active>210,handoff10=active>500,still12=active>600,
                         early_drops=drop<=100,net_turns=np.array(row['turns'])))
    return dict(arms=arms,initial=initial,path=path)
def run(kind,s):
    pats=['*.json','*_initial.npz','*_support_mask.npy','*_closure.npy','*_modes.npy','*_successful_poses.npz']
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=12 -o BatchMode=yes',
        *['--include=fusion_'+kind+k for k in pats],'--exclude=*',
        '3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(folder)+'/'],check=True,timeout=250)
    bs=[batch(kind,s,l,seed) for l,seed in zip('AB',s['seeds'],strict=True)]
    if not all(bs):return
    names=s['names']
    result=dict(seeds=s['seeds'],names=names,primary=s['primary'],initial=[b['initial'] for b in bs],
        n_per_arm=2*s['n'],metrics={},clearance=evaluate([b['path'] for b in bs],names,[(names[i],names[j]) for i,j in s['comparisons']]))
    rng=np.random.default_rng(437165)
    for key in bs[0]['arms'][0]:
        samples=[np.stack([k[key] for k in b['arms']]).astype(float) for b in bs]
        pairs=[]
        for i,j in s['comparisons']:
            obs=[a[j]-a[i] for a in samples]
            draw=sum(rng.choice(v,(12000,len(v))).mean(1) for v in obs)/2
            pairs.append(dict(left=names[i],right=names[j],delta=float(np.mean(obs)),ci=np.quantile(draw,[.025,.975]).tolist()))
        result['metrics'][key]=dict(by_seed=[(a.mean(1) if key=='net_turns' else a.sum(1).astype(int)).tolist() for a in samples],comparisons=pairs)
    target=folder/s['out']
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(target)
if __name__=='__main__':
    kind=sys.argv[1]
    s=specs[kind]
    while not (folder/s['out']).is_file():
        try:run(kind,s)
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as e:print(e,flush=True)
        if not (folder/s['out']).is_file():time.sleep(45)
