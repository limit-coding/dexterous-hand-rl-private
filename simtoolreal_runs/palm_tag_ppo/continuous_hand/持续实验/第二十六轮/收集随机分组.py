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
seeds=[148362,762491]
paths=[folder/f'fusion_landmark26_{k}.json' for k in 'AB']

def update():
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=8 -o BatchMode=yes',
        '--include=fusion_landmark26*.json','--include=fusion_landmark26*_successful_poses.npz',
        '--exclude=*',remote,str(folder)+'/'],check=True,timeout=240)
    batches=[]
    for p,seed in zip(paths,seeds):
        arc=p.with_name(p.stem+'_successful_poses.npz')
        geometry=arc.with_name(arc.stem+'_clearance.json')
        if arc.exists() and not geometry.exists():
            analyze(arc)
        verified=p.with_name(p.stem+'_verified.json')
        if not (verified.exists() and geometry.exists()):
            continue
        r=json.loads(p.read_text())
        v=json.loads(verified.read_text())
        g=json.loads(geometry.read_text())
        assert r['seed']==v['seed']==g['seed']==seed
        row=r['rows'][0]
        a={k:np.asarray(r['allocation'][k]) for k in ('arm','block','stratum')}
        ids=np.asarray(g['trials'],int)
        np.testing.assert_array_equal(np.flatnonzero(row['passed']),np.sort(ids))
        clear=np.zeros(r['n'],bool)
        clear[ids]=np.asarray(g['minimum_mm'])>1.
        a.update(passed=np.asarray(row['passed']),late48=np.asarray(v['late_qualified']),drops=np.asarray(row['drops']),clear=clear)
        batches.append(a)
    if len(batches)!=2:
        return
    rng=np.random.default_rng(324816)
    results=[]
    for population in ['eligible_12s','alive_at_12s','all_starts']:
        masks=[{'eligible_12s':s['stratum']==2,'alive_at_12s':s['stratum']>0,'all_starts':np.ones_like(s['arm'],bool)}[population] for s in batches]
        for metric in ('passed','late48','drops','clear'):
            records=[]
            counts=[]
            for mask,s in zip(masks,batches):
                totals=[dict(n=int((mask&(s['arm']==i)).sum()),events=int(s[metric][mask&(s['arm']==i)].sum())) for i in range(3)]
                counts.append(totals)
                complete=mask&(s['block']>=0)
                idx=np.flatnonzero(complete)
                order=idx[np.lexsort((s['arm'][idx],s['block'][idx]))]
                records.append(s[metric][order].astype(int).reshape(-1,3))
            comparisons=[]
            for a,b in [(0,2),(0,1)]:
                delta=[x[:,b]-x[:,a] for x in records]
                boot=sum(rng.choice(d,(12000,len(d))).sum(1) for d in delta)/sum(map(len,delta))
                comparisons.append(dict(arms=[a,b],complete_blocks=sum(map(len,delta)),
                    difference_pp=float(100*np.concatenate(delta).mean()),ci_pp=(np.quantile(boot,[.025,.975])*100).tolist()))
            results.append(dict(population=population,outcome=metric,all_counts_by_seed=counts,paired_complete_blocks=comparisons))
    file=folder/'十二秒后随机分组两批.json'
    tmp=file.with_suffix('.partial')
    tmp.write_text(json.dumps(dict(seeds=seeds,arms=['original','fast','local'],rows=results),indent=2,allow_nan=False))
    tmp.replace(file)

if __name__=='__main__':
    while not (folder/'十二秒后随机分组两批.json').exists():
        try:
            update()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as exc:
            print(exc,flush=True)
        time.sleep(55)
