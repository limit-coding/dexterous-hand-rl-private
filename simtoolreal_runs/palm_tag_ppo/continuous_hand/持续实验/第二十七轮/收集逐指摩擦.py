from pathlib import Path
import json
import sys
import subprocess
import time
from zipfile import BadZipFile
import numpy as np

folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from palm_mesh_review import analyze

remote='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
names=['uniform','thumb_low_ring_high','thumb_high_ring_low','both_low','both_high']
pairs=[(.5,.5),(.35,.65),(.65,.35),(.35,.35),(.65,.65)]
files=[folder/f'fusion_uneven27_{k}.json' for k in 'AB']
seeds=[428176,795134]

def batch(p,s):
    r=json.loads(p.read_text())
    assert r['seed']==s and r['steps']==3000 and r['n']==128
    assert r['finger_order']==['thumb','index','middle','ring','pinky']
    assert r['readback_envs']==[128]*5 and r['separated_shapes']==[2,1,1,1,1,1,5]
    assert r['checkpoint_sha256']=='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
    assert r['max_phase_step_error']<1.e-5 and r['full_steps']==2380
    g=json.loads(p.with_name(p.stem+'_successful_poses_clearance.json').read_text())
    with np.load(p.with_name(p.stem+'_initial.npz')) as z:
        assert int(z['seed'])==s==g['seed']
        for k in ('pose','joints'):
            a=z[k]
            assert a.shape[:2]==(5,128)
            np.testing.assert_array_equal(a,np.broadcast_to(a[0],a.shape))
    rows=[]
    for row,name,(thumb,ring) in zip(r['rows'],names,pairs,strict=True):
        assert row['condition']==name and row['pad_mu_by_finger']==[thumb,.5,.5,ring,.5]
        assert row['palm_mu']==.1 and row['cube_mu']==row['shell_mu']==.8
        assert row['rate_factor']==1. and row['finger_lag_ms']==[0,80,60,40,20]
        drop=np.asarray(row['first_drop_tick'])
        passed=(drop<0)&~np.asarray(row['invalid'])&(np.asarray(row['turns'])>=6)&(np.asarray(row['min2'])>=15)&(np.asarray(row['last10'])>=1)
        np.testing.assert_array_equal(passed,row['passed'])
        idx=np.asarray(g['arms'])==name
        trials=np.asarray(g['trials'],int)[idx]
        np.testing.assert_array_equal(np.sort(trials),np.where(passed)[0])
        clear=np.zeros(r['n'],bool)
        clear[trials]=np.asarray(g['minimum_mm'])[idx]>1.
        rows.append(dict(passed=passed,drops=drop>0,drops_by_4p2s=(drop>0)&(drop<=210),strict_clear=clear))
    return rows

def review():
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=8 -o BatchMode=yes',
        '--include=fusion_uneven27*.json','--include=fusion_uneven27*_successful_poses.npz',
        '--include=fusion_uneven27*_initial.npz','--exclude=*',remote,str(folder)+'/'],check=True,timeout=240)
    for p in files:
        arc=p.with_name(p.stem+'_successful_poses.npz')
        if arc.exists() and not arc.with_name(arc.stem+'_clearance.json').exists():
            analyze(arc)
    if not all(p.with_name(p.stem+'_successful_poses_clearance.json').exists() for p in files):
        return
    data=[batch(p,s) for p,s in zip(files,seeds)]
    rows={}
    rng=np.random.default_rng(328173)
    for k in data[0][0]:
        arrays=[np.array([r[k] for r in d],int) for d in data]
        effects={}
        for label,coef in {
            'same_mean_thumb_high_minus_ring_high':[0,-1,1,0,0],
            'both_high_minus_low':[0,0,0,-1,1],
            'factorial_interaction':[0,-1,-1,1,1],
            'high_thumb_minus_uniform':[-1,0,1,0,0],
            'high_ring_minus_uniform':[-1,1,0,0,0],
        }.items():
            delta=[np.array(coef)@a for a in arrays]
            draw=sum(rng.choice(d,(12000,len(d))).mean(1) for d in delta)/2
            effects[label]=dict(delta_pp=float(100*np.mean(delta)),ci_pp=(np.quantile(draw,[.025,.975])*100).tolist())
        rows[k]=dict(by_seed=[a.sum(1).tolist() for a in arrays],total=sum(a.sum(1) for a in arrays).tolist(),effects=effects)
    dest=folder/'逐指摩擦两批.json'
    tmp=dest.with_suffix('.partial')
    tmp.write_text(json.dumps(dict(seeds=seeds,n_per_condition=256,arms=names,rows=rows),indent=2,allow_nan=False))
    tmp.replace(dest)

if __name__=='__main__':
    while not (folder/'逐指摩擦两批.json').exists():
        try:
            review()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as e:
            print(e,flush=True)
        time.sleep(55)
