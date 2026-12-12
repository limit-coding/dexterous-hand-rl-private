from pathlib import Path
import json
import subprocess
import sys
import time
from zipfile import BadZipFile
import numpy as np
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from pad_clearance_compare import evaluate
from palm_mesh_review import analyze

names=[f'rate{r}_{c}' for r in (100,110) for c in ('original','target','opposite')]
pairs=[(0,1),(2,1),(3,4),(5,4)]
seeds=[275913,689174]
paths=[folder/f'fusion_localrate26_{i}.json' for i in 'AB']
remote='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'


def save(name,record):
    p=folder/name
    t=p.with_suffix('.partial')
    t.write_text(json.dumps(record,indent=2,allow_nan=False))
    t.replace(p)


def audit():
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=8 -o BatchMode=yes',
        '--include=fusion_localrate26*.json','--include=fusion_localrate26*_initial.npz',
        '--include=fusion_localrate26*_successful_poses.npz','--exclude=*',remote,str(folder)+'/'],check=True,timeout=240)
    batches=[]
    for p,seed in zip(paths,seeds):
        arc=p.with_name(p.stem+'_successful_poses.npz')
        if arc.exists() and not arc.with_name(arc.stem+'_clearance.json').exists():
            analyze(arc)
        late=p.with_name(p.stem+'_late.json')
        if not p.exists() or not late.exists():
            continue
        r=json.loads(p.read_text())
        late=json.loads(late.read_text())
        assert r['seed']==late['seed']==seed and r['n']==128 and r['steps']==3000 and r['radius_mm']==.5
        assert r['first_ramp_tick']==600 and r['full_rate_tick']==620 and r['full_steps']==2380
        assert r['phase_clock_drift']<1.e-6 and r['max_phase_step_error']<1.e-5
        assert r['checkpoint_sha256']=='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
        with np.load(p.with_name(p.stem+'_initial.npz')) as z:
            for k in ('pose','joints'):
                x=z[k]
                np.testing.assert_array_equal(x,np.broadcast_to(x[0],x.shape))
            assert z['pose'].shape==(6,128,7) and np.abs(z['jitter_m']).max()<=.0005
        rows=[]
        for i,(arm,window) in enumerate(zip(r['rows'],late['rows'],strict=True)):
            assert arm['condition']==window['condition']==names[i]
            assert arm['phase_center']==[None,1/16,9/16][i%3] and arm['pad_mu']==.5
            assert arm['rate_factor']==[1.,1.1][i//3] and arm['schedule']=='scan' and arm['finger_lag_ms']==[0,80,60,40,20]
            drops=np.array(arm['drops'])
            passed=~(drops|np.array(arm['invalid']))&(np.array(arm['min2'])>=15)&(np.array(arm['turns'])>=6)&(np.array(arm['last10'])>=1)
            np.testing.assert_array_equal(passed,arm['passed'])
            rows.append(dict(passed=passed,drops=drops,late48=window['qualified_late48']))
        batches.append(rows)
    if len(batches)!=2:
        return
    rng=np.random.default_rng(829531)
    results={}
    for outcome in ['passed','drops','late48']:
        arr=[np.array([row[outcome] for row in b],dtype=int) for b in batches]
        comparisons=[]
        for a,b in pairs:
            d=[v[b]-v[a] for v in arr]
            boot=sum(rng.choice(x,(12000,len(x))).mean(1) for x in d)/2
            comparisons.append(dict(left=names[a],right=names[b],diff_pp=float(np.mean(d)*100),
                               ci_pp=(np.quantile(boot,[.025,.975])*100).tolist()))
        results[outcome]=dict(by_seed=[v.sum(1).tolist() for v in arr],
                         pooled=(arr[0].sum(1)+arr[1].sum(1)).tolist(),comparisons=comparisons)
    save('局部节奏两批.json',dict(seeds=seeds,n_per_condition=256,conditions=names,measures=results))
    if all(p.with_name(p.stem+'_successful_poses_clearance.json').exists() for p in paths):
        save('局部节奏两批避掌.json',evaluate(paths,names,[(names[a],names[b]) for a,b in pairs]))


if __name__=='__main__':
    while not (folder/'局部节奏两批避掌.json').exists():
        try:
            audit()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as exc:
            print(exc,flush=True)
        time.sleep(55)
