"""Audit zero-start auxiliary policies, motor groups and independent matched 60-second evaluations."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from zipfile import BadZipFile
import numpy as np

code=Path(__file__).resolve().parent
folder=code.parent
sys.path.insert(0,str(folder.parents[1]))
from palm_mesh_review import analyze
from pad_clearance_compare import evaluate

prefix='fusion_support29'
seeds=[247618,975231]
names=['reference','stroke','support']
motors=[[],[2,4,5],[0,1,3]]
paths=[folder/f'{prefix}_{name}.json' for name in 'AB']
target=folder/'支撑指修正两批.json'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check(r,n):
    assert r['locked_parent_sha256']=='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
    assert r['initial_extra_sha256']==sha(code/'zero.pt')
    assert r['active_decisions']==62 and r['aux_bound']==.025 and r['last_aux_tick']==519
    assert r['guard_distance_m']==.01 and r['guard_ticks']==[211,500]
    assert r['finger_mu']==[.65,.5,.5,.35,.5] and r['readback_envs']==[n]*len(r['rows'])
    for row in r['rows']:
        assert row['aux_motors']==motors[names.index(row['condition'])]
        assert row['finger_lag_ms']==[0,80,60,40,20] and row['hold_ticks']==30
        assert 0<=row['aux_peak']<=.025001 and (row['aux_peak']==0)==(row['condition']=='reference')
        assert 0<=row['max_frames_changed']<=310
def audit():
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=9 -o BatchMode=yes',
       *['--include='+prefix+k for k in ['*.json','*_iter*.pt','*_initial.npz','*_successful_poses.npz']],
       '--exclude=*','3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(folder)+'/'],check=True,timeout=240)
    for path in paths:
        arc=path.with_name(path.stem+'_successful_poses.npz')
        if arc.exists() and not arc.with_name(arc.stem+'_clearance.json').exists():
            analyze(arc)
    if not all(p.with_name(p.stem+suffix).exists() for p in paths for suffix in ['_successful_poses_clearance.json','_gates.json']):
        return
    models=[code/'zero.pt']
    for branch in names[1:]:
        previous=models[0]
        for i in range(1,7):
            base=f'{prefix}_{branch}'
            r=json.loads((folder/f'{base}_train_{i}.json').read_text())
            assert r['seed']==614285+173*i and r['n']==128 and r['steps']==520
            check(r,128)
            assert r['rows'][0]['condition']==branch and r['model_files'][0]['sha256']==sha(previous)
            assert r['training']['decision_steps']==62 and r['training']['valid_decisions']>0 and r['guard_cost_max']>0
            previous=folder/f'{base}_iter{i:02d}.pt'
        models.append(previous)
    batches=[]
    for path,seed in zip(paths,seeds,strict=True):
        r=json.loads(path.read_text())
        assert (r['seed'],r['steps'],r['n'])==(seed,3000,128)
        check(r,128)
        assert r['guard_cost_max']==0 and [a['sha256'] for a in r['model_files']]==list(map(sha,models))
        with np.load(path.with_name(path.stem+'_initial.npz')) as z:
            assert int(z['seed'])==seed and z['pose'].shape==(3,128,7)
            for k in ['pose','joints']:
                np.testing.assert_array_equal(z[k],np.broadcast_to(z[k][0],z[k].shape))
        g=json.loads(path.with_name(path.stem+'_gates.json').read_text())
        assert g['seed']==seed
        arms=[]
        for row,gate,name in zip(r['rows'],g['rows'],names,strict=True):
            assert row['condition']==gate['condition']==name and not any(row['invalid'])
            drop,slow=(np.array(gate[k]) for k in ['first_drop_tick','first_slow_end_tick'])
            passed=(drop>3000)&(slow>3000)&(np.array(row['turns'])>=6)&(np.array(row['last10'])>=1)
            np.testing.assert_array_equal(passed,row['passed'])
            arms.append(dict(passed=passed,dropped=drop<=3000,qualified_12=(drop>600)&(slow>600)))
        batches.append(arms)
    rng=np.random.default_rng(395861)
    out=dict(seeds=seeds,names=names,n_each=256,metrics={})
    for key in batches[0][0]:
        values=[np.stack([v[key] for v in b]).astype(int) for b in batches]
        pairs=[]
        for a,b in [(1,2),(0,2),(0,1)]:
            delta=[v[b]-v[a] for v in values]
            draw=sum(rng.choice(x,(12000,len(x))).mean(1) for x in delta)/2
            pairs.append(dict(left=names[a],right=names[b],delta_pp=float(100*np.mean(delta)),ci_pp=(np.quantile(draw,[.025,.975])*100).tolist()))
        out['metrics'][key]=dict(by_seed=[v.sum(1).tolist() for v in values],paired=pairs)
    out['clearance']=evaluate(paths,names,[(names[1],names[2]),(names[0],names[2]),(names[0],names[1])])
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False))
    tmp.replace(target)
if __name__=='__main__':
    while not target.exists():
        try:
            audit()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as e:
            print(e,flush=True)
        time.sleep(45)
