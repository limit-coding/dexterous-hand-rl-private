from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
from zipfile import BadZipFile
import numpy as np
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from palm_mesh_review import analyze
from pad_clearance_compare import evaluate
seeds=[267148,729841]
names=['reference','width4','width10']
prefix='fusion_guardwidth28'
paths=[folder/f'{prefix}_{lab}.json' for lab in 'AB']
out=folder/'提前避掌训练两批.json'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def collect():
    pats=['*.json','*_iter*.pt','*_initial.npz','*_successful_poses.npz']
    subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',
        *['--include='+prefix+p for p in pats],'--exclude=*',
        '3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(folder)+'/'],check=True,timeout=210)
    for path in paths:
        arc=path.with_name(path.stem+'_successful_poses.npz')
        if arc.exists() and not arc.with_name(arc.stem+'_clearance.json').exists():
            analyze(arc)
    if not all(p.with_name(p.stem+suffix).exists() for p in paths for suffix in ['_successful_poses_clearance.json','_gates.json']):
        return
    warm=folder.parent/'第十八轮/fusion_spawnppo18_iter12.pt'
    weights=[warm]
    for mm in [4,10]:
        prior=warm
        for it in range(1,5):
            key=f'{prefix}_w{mm}'
            r=json.loads((folder/f'{key}_train_{it}.json').read_text())
            assert r['seed']==843951+197*it and r['steps']==600 and r['n']==96 and r['training']['valid_decisions']>0
            assert r['training']['decision_steps']==78 and r['model_files'][0]['sha256']==digest(prior)
            assert r['guard_distance_m']==mm*.001 and r['guard_cost_max']>0
            assert r['finger_mu']==[.65,.5,.5,.35,.5] and r['readback_envs']==[96]
            prior=folder/f'{key}_iter{it:02d}.pt'
        weights.append(prior)
    batches=[]
    for path,seed in zip(paths,seeds,strict=True):
        r=json.loads(path.read_text())
        assert r['seed']==seed and r['n']==128 and r['steps']==3000 and r['guard_cost_max']==0
        assert r['training_margins_mm']==[None,4,10] and r['readback_envs']==[128]*3
        assert r['finger_mu']==[.65,.5,.5,.35,.5] and r['guard_ticks']==[211,500]
        assert r['first_modifiable_tick']==210 and r['full_weight_tick']==230
        with np.load(path.with_name(path.stem+'_initial.npz')) as z:
            assert int(z['seed'])==seed and z['pose'].shape==(3,128,7)
            for k in ['pose','joints']:
                np.testing.assert_array_equal(z[k],np.broadcast_to(z[k][0],z[k].shape))
        gates=json.loads(path.with_name(path.stem+'_gates.json').read_text())
        assert gates['seed']==seed
        arms=[]
        for row,g,model,w,name in zip(r['rows'],gates['rows'],r['model_files'],weights,names,strict=True):
            assert model['sha256']==digest(w) and row['condition']==g['condition']==name and not any(row['invalid'])
            assert row['hold_ticks']==30 and row['finger_lag_ms']==[0,80,60,40,20]
            drop,slow=[np.array(g[k]) for k in ['first_drop_tick','first_slow_end_tick']]
            passed=(drop>3000)&(slow>3000)&(np.array(row['turns'])>=6)&(np.array(row['last10'])>=1)
            np.testing.assert_array_equal(passed,row['passed'])
            arms.append(dict(passed=passed,dropped=drop<=3000,entry12=(drop>600)&(slow>600)))
        batches.append(arms)
    rng=np.random.default_rng(352718)
    result=dict(seeds=seeds,n_per_condition=256,names=names,rows={})
    for k in batches[0][0]:
        arr=[np.stack([v[k] for v in b]).astype(int) for b in batches]
        delta=[a[2]-a[1] for a in arr]
        draw=sum(rng.choice(v,(12000,len(v))).mean(1) for v in delta)/2
        result['rows'][k]=dict(by_seed=[a.sum(1).tolist() for a in arr],width10_minus4_pp=float(np.mean(delta)*100),
                               ci_pp=(np.quantile(draw,[.025,.975])*100).tolist())
    result['clearance']=evaluate(paths,names,[(names[1],names[2]),(names[0],names[2])])
    tmp=out.with_suffix('.partial')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(out)

if __name__=='__main__':
    while not out.exists():
        try:
            collect()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as exc:
            print(exc,flush=True)
        time.sleep(45)
