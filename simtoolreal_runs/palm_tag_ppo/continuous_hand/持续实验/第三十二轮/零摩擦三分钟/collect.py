"""Reconstruct cumulative minute criteria for the paired three-minute surface comparison."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from zipfile import BadZipFile
import numpy as np
here=Path(__file__).resolve().parent
folder=here.parent
sys.path.insert(0,str(here.parents[2]))
from palm_mesh_review import analyze
from pad_clearance_compare import evaluate

arms=['stock','dual_normal','normal_only','unsupported']
pairs=[(arms[1],arms[2]),(arms[3],arms[2]),(arms[0],arms[1])]
seeds=[379548,695821]
target=folder/'零摩擦三分钟两批.json'

def batch(lab,s):
    stem='fusion_longfric32_'+lab
    path=folder/(stem+'.json')
    arc=folder/(stem+'_successful_poses.npz')
    ground=folder/(stem+'_ground.json')
    if not path.exists() or not arc.exists() or not ground.exists():return
    check=json.loads(ground.read_text())
    assert check['seed']==s and check['steps']==9000 and min(check['min_bound_mm'])>2
    r=json.loads(path.read_text())
    minutes=json.loads((folder/(stem+'_180s.json')).read_text())
    assert (r['seed'],r['n'],r['steps'])==(s,64,9000)
    assert minutes['seed']==s and minutes['seconds']==180 and len(minutes['minutes'])==3
    assert r['checkpoint_sha256']=='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
    coupon=folder.parent/'第三十一轮/分离掌面摩擦/fusion_friction31_coupon.json'
    assert r['verified_coupon_sha256']==hashlib.sha256(coupon.read_bytes()).hexdigest()
    assert r['cube_shapes']==[1,2,2,2] and r['readback_envs']==[64]*4
    layout=np.asarray(minutes['layout'])
    with np.load(folder/(stem+'_initial.npz')) as z:
        np.testing.assert_array_equal(layout,z['layout'])
        for k in ('pose','joints'):
            np.testing.assert_array_equal(z[k],np.broadcast_to(z[k][0],z[k].shape))
    np.testing.assert_array_equal(np.load(folder/(stem+'_modes.npy'))[layout],np.broadcast_to(np.arange(4)[:,None],layout.shape))
    drop=np.asarray(minutes['first_drop'])
    end=np.asarray(minutes['first_end'])
    assert not any(np.asarray(minutes['first_invalid'])>0)
    flags=[]
    drops=[]
    previous=np.ones(256,bool)
    for m,row in enumerate(minutes['minutes'],1):
        elapsed=m*3000
        finished=(end>=0)&(end<=elapsed)
        dropped=(drop>=0)&(drop<=elapsed)
        eligible=(~finished)&(~dropped)&(np.asarray(row['segment_turns'])>=6)&(np.asarray(row['last10'])>=1)&(np.asarray(row['min2'])>=15)
        np.testing.assert_array_equal(row['passed'],eligible)
        previous=previous&eligible
        np.testing.assert_array_equal(row['cumulative_passed'],previous)
        flags.append(previous[layout])
        drops.append(dropped[layout])
    for i,row in enumerate(r['rows']):
        assert row['condition']==arms[i] and row['palm_support']==(i!=3)
        assert row['cube_mu_at_palm']==[.8,.8,0.,None][i] and row['cube_mu_at_fingers']==.8
        assert row['finger_lag_ms']==[0,80,60,40,20] and row['pad_mu_by_finger']==[.65,.5,.5,.35,.5]
        np.testing.assert_array_equal(row['passed'],flags[-1][i])
        np.testing.assert_array_equal(row['drops'],drops[-1][i])
    if not arc.with_name(arc.stem+'_clearance.json').exists():analyze(arc)
    return path,np.stack(flags),np.stack(drops)

def review():
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=12 -o BatchMode=yes',
        *['--include=fusion_longfric32'+s for s in ['*.json','*_initial.npz','*_modes.npy','*_successful_poses.npz']],
        '--exclude=*','3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(folder)+'/'],check=True,timeout=260)
    tests=[batch(lab,s) for lab,s in zip('AB',seeds)]
    if not all(tests):return
    paths,flags,drops=zip(*tests)
    out=dict(seeds=seeds,n_per_condition=128,arms=arms,intervals={},
        clearance=evaluate(paths,arms,pairs,steps=9000))
    rng=np.random.default_rng(619247)
    for name,metrics in [('passed',flags),('dropped',drops)]:
        rows=[]
        for i in range(3):
            by_seed=[v[i].sum(1) for v in metrics]
            comparisons=[]
            for l,r in pairs:
                diff=[v[i,arms.index(r)].astype(float)-v[i,arms.index(l)] for v in metrics]
                draws=sum(rng.choice(d,(12000,len(d))).mean(1) for d in diff)/2
                comparisons.append(dict(left=l,right=r,delta=float(np.mean(diff)),ci=np.quantile(draws,[.025,.975]).tolist()))
            rows.append(dict(seconds=60*(i+1),counts=np.sum(by_seed,axis=0).tolist(),by_seed=[v.tolist() for v in by_seed],paired=comparisons))
        out['intervals'][name]=rows
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False))
    tmp.replace(target)

if __name__=='__main__':
    while not target.exists():
        try:review()
        except (subprocess.SubprocessError, EOFError,BadZipFile,json.JSONDecodeError) as exc:print(exc,flush=True)
        if not target.exists():time.sleep(40)
