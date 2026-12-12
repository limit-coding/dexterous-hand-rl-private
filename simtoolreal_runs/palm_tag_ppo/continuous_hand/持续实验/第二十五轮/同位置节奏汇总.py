"""Pair within lane, then resample whole starting positions including both crossover assignments."""
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from 收集三轴控制 import remote,save

folder=Path(__file__).resolve().parent
dest=folder/'同位置节奏两批.json'


def summarize(data):
    assert [r['seed'] for r in data]==[591826,324785]
    rng=np.random.default_rng(519437)
    tables=[]
    controls=[]
    for mu in [.8,.5,.3]:
        groups=[[row for row in batch['rows'] if row['mu']==mu] for batch in data]
        for rows in groups:
            assert [r['original_rate'] for r in rows]==[1.,.9,1.1]
        for outcome,a,b in [('passed','minutely_pass_original','minutely_pass_swapped'),('dropped','drop_original','drop_swapped')]:
            for subset in ['all','identical_before_change','held_and_within_tolerance']:
                by_seed=[]
                indices=[]
                for rows in groups:
                    normal=np.array([rows[0][a],rows[2][b]],dtype=int)
                    fast=np.array([rows[0][b],rows[2][a]],dtype=int)
                    two=[rows[0],rows[2]]
                    keep=np.ones_like(normal,bool)
                    if subset=='identical_before_change':
                        keep=np.array([r['identical_first12'] for r in two])
                    if subset=='held_and_within_tolerance':
                        keep=np.array([np.array(r['both_held_at_12'])&(np.array(r['max_separation_mm'])<=.05)&
                                       (np.array(r['max_orientation_deg'])<=.1) for r in two])
                    by_seed.append(dict(pairs=int(keep.sum()),normal=int(normal[keep].sum()),fast=int(fast[keep].sum())))
                    indices.append((np.sum((fast-normal)*keep,axis=0),np.sum(keep,axis=0)))
                denominator=sum(v['pairs'] for v in by_seed)
                counts=[sum(v[k] for v in by_seed) for k in ('normal','fast')]
                ci=None
                if denominator:
                    diff=np.zeros(12000)
                    total=np.zeros(12000)
                    for sums,ns in indices:
                        take=rng.integers(0,len(ns),(len(diff),len(ns)))
                        diff+=sums[take].sum(1)
                        total+=ns[take].sum(1)
                    ci=(100*np.quantile(diff[total>0]/total[total>0],[.025,.975])).tolist()
                tables.append(dict(mu=mu,outcome=outcome,subset=subset,pairs=denominator,normal=counts[0],fast=counts[1],
                     diff_pp=100*(counts[1]-counts[0])/denominator if denominator else None,ci_pp=ci,by_seed=by_seed))
        placebo=[g[1] for g in groups]
        controls.append(dict(mu=mu,pairs=sum(len(r['identical_first12']) for r in placebo),
            identical_prefix=sum(sum(r['identical_first12']) for r in placebo),
            disagreement_60s=sum(int(np.count_nonzero(np.not_equal(r['minutely_pass_original'],r['minutely_pass_swapped']))) for r in placebo)))
    return dict(seeds=[d['seed'] for d in data],unchanged_rate90=controls,rows=tables)


if __name__=='__main__':
    while not dest.exists():
        try:
            subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=9 -o BatchMode=yes',
                '--include=fusion_ratecross25*.json','--exclude=*',remote,str(folder)+'/'],check=True,timeout=180)
            paths=[folder/f'fusion_ratecross25_{k}_audit.json' for k in 'AB']
            if all(p.exists() for p in paths):
                save(dest.name,summarize([json.loads(p.read_text()) for p in paths]))
                break
        except (subprocess.SubprocessError,json.JSONDecodeError) as e:
            print(e,flush=True)
        time.sleep(55)
