"""Pool two independent same-placement three-minute trials with their pairing preserved."""
import argparse
import json
from pathlib import Path
import numpy as np
from endurance_progress import summarize


def pool(paths):
    data=[json.loads(p.read_text()) for p in paths]
    for r in data:
        summarize(r)
    seeds=[r['seed'] for r in data]
    assert len(set(seeds))==len(data)==2 and all(r['seconds']==180 and r['arms']==data[0]['arms'] for r in data)
    rng=np.random.default_rng(846321)
    out=[]
    for minute in (1,2,3):
        observations=[]
        for d in data:
            layout=np.asarray(d['layout'])
            passed=np.asarray(d['minutes'][minute-1]['cumulative_passed'])[layout]
            tick=np.asarray(d['first_drop'])[layout]
            drops=(tick>=0)&(tick<=3000*minute)
            observations.append((passed,drops))
        row=dict(minute=minute)
        for j,key in enumerate(['passed','drops']):
            arrays=[v[j] for v in observations]
            delta=[v[1].astype(int)-v[0].astype(int) for v in arrays]
            boot=sum(rng.choice(d,(12000,len(d))).sum(1) for d in delta)/sum(map(len,delta))
            counts=np.sum([v.sum(1) for v in arrays],axis=0)
            row[key]=dict(counts=counts.tolist(),difference_pp=100*np.concatenate(delta).mean(),
                          ci_pp=(100*np.quantile(boot,[.025,.975])).tolist())
        out.append(row)
    return dict(seeds=seeds,radius_mm=data[0]['arms'][0][1],n=sum(r['n'] for r in data),rows=out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('reports',nargs=2,type=Path)
    a=p.parse_args()
    row=pool(a.reports)
    a.dest.write_text(json.dumps(row,indent=2,allow_nan=False))
    print(row)
