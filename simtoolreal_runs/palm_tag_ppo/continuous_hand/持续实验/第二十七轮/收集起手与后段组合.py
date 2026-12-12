"""Rebuild the randomized pairs and verify the no-switch and switch policy outcomes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from zipfile import BadZipFile
import numpy as np
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from palm_mesh_review import analyze
remote='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
sources=[folder.parent/'第十八轮/fusion_spawnppo18_iter12.pt',folder.parent/'第二十二轮/fusion_padtrain22_constant_iter04.pt']
seeds=[387651,945217]
paths=[folder/f'fusion_switch27_{lab}.json' for lab in 'AB']

def batch(p,s):
    r=json.loads(p.read_text())
    g=json.loads(p.with_name(p.stem+'_successful_poses_clearance.json').read_text())
    late=json.loads(p.with_name(p.stem+'_late.json').read_text())
    assert r['seed']==g['seed']==late['seed']==s and r['n']==384 and r['steps']==3000 and r['landmark_seconds']==12.
    assert r['model_sha256']==[hashlib.sha256(w.read_bytes()).hexdigest() for w in sources]
    assert r['shift_mm']==[-.6,6.6,5.1] and r['material_shapes']==[2,5,5]
    with np.load(p.with_name(p.stem+'_initial.npz')) as z:
        for k in ['pose','joints']:
            np.testing.assert_array_equal(z[k][0],z[k][1])
    out=[]
    for i,row in enumerate(r['rows']):
        assert row['condition']==['early_warm','early_constant'][i] and not any(row['invalid'])
        assert row['pad_mu']==.5 and row['finger_lag_ms']==[0,80,60,40,20]
        d=row['randomized']
        arm,block,st,rank=[np.asarray(d[k]) for k in ['late','pair','stratum','rank']]
        rng=np.random.default_rng(np.random.SeedSequence([s,i,8418]))
        counter=0
        for key in np.unique(st):
            ids=np.flatnonzero(st==key)
            order=ids[np.lexsort((rng.random(len(ids)),rank[ids]))]
            for j in range(0,len(ids),2):
                pair=order[j:j+2]
                np.testing.assert_array_equal(arm[pair],rng.permutation(2)[:len(pair)])
                assert np.all(block[pair]==(counter if len(pair)==2 else -1))
                counter+=int(len(pair)==2)
        drop=np.array(row['first_drop_tick'])
        np.testing.assert_array_equal(st==0,(drop>0)&(drop<=600))
        np.testing.assert_array_equal(st==2,late['rows'][i]['first12_qualified'])
        passed=(drop<0)&(np.array(row['min2'])>=15)&(np.array(row['turns'])>=6)&(np.array(row['last10'])>=1)
        np.testing.assert_array_equal(passed,row['passed'])
        assert np.all(~passed|(st==2))
        idx=np.asarray(g['arms'])==row['condition']
        trials=np.array(g['trials'],int)[idx]
        np.testing.assert_array_equal(np.sort(trials),np.flatnonzero(passed))
        clear=np.zeros(r['n'],bool)
        clear[trials]=np.array(g['minimum_mm'])[idx]>1.
        change=np.asarray(row['maximum_motor_change_vs_keep'])
        assert (change[arm==i]==0).all() and change[arm!=i].max()>0
        out.append(dict(arm=arm,pair=block,stratum=st,passed=passed,strict_clear=clear,late48=np.array(late['rows'][i]['qualified_late48']),
                        drop=drop>0))
    return out

def review():
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=8 -o BatchMode=yes','--include=fusion_switch27*.json',
        '--include=fusion_switch27*_successful_poses.npz','--include=fusion_switch27*_initial.npz','--exclude=*',
        remote,str(folder)+'/'],check=True,timeout=240)
    for p in paths:
        arc=p.with_name(p.stem+'_successful_poses.npz')
        if arc.exists() and not arc.with_name(arc.stem+'_clearance.json').exists():
            analyze(arc)
    if not all(p.with_name(p.stem+suffix).exists() for p in paths for suffix in ['_late.json','_successful_poses_clearance.json']):
        return
    batches=[batch(p,s) for p,s in zip(paths,seeds)]
    rng=np.random.default_rng(268741)
    rows=[]
    for i in range(2):
        for pop in ('eligible','all'):
            for metric in ('passed','strict_clear','late48','drop'):
                counts=[]
                diffs=[]
                for run in batches:
                    d=run[i]
                    mask=d['stratum']==2 if pop=='eligible' else np.ones(len(d['arm']),bool)
                    counts.append([dict(n=int((mask&(d['arm']==k)).sum()),events=int(d[metric][mask&(d['arm']==k)].sum())) for k in range(2)])
                    valid=np.flatnonzero(mask&(d['pair']>=0))
                    order=valid[np.lexsort((d['arm'][valid],d['pair'][valid]))]
                    a=d[metric][order].astype(int).reshape(-1,2)
                    diffs.append(a[:,0]-a[:,1])
                n=sum(map(len,diffs))
                boot=sum(rng.choice(v,(12000,len(v))).sum(1) for v in diffs)/n
                rows.append(dict(early=i,population=pop,metric=metric,by_seed_counts=counts,pairs=n,
                    late_warm_minus_constant_pp=float(100*np.concatenate(diffs).mean()),
                    ci_pp=(np.quantile(boot,[.025,.975])*100).tolist()))
    dest=folder/'起手与后段组合两批.json'
    tmp=dest.with_suffix('.partial')
    tmp.write_text(json.dumps(dict(seeds=seeds,policy_order=['warm','constant'],rows=rows),indent=2,allow_nan=False))
    tmp.replace(dest)
if __name__=='__main__':
    while not (folder/'起手与后段组合两批.json').exists():
        try:
            review()
        except (subprocess.SubprocessError,BadZipFile,EOFError,json.JSONDecodeError) as e:
            print(e,flush=True)
        time.sleep(55)
