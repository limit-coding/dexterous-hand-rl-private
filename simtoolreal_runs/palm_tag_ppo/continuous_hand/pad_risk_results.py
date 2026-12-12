"""Compare randomized, same-risk pairs with complete assignment at 1.2 seconds."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    r=json.loads(path.read_text())
    assert r['mode']=='validate' and r['steps']==3000 and len(r['settings'])==2
    row=r['rows'][0]
    flag,live,action,block,risk=[np.asarray(r[k]) for k in ('warning','eligible','action','block','risk')]
    peak=np.asarray(r['peak_offset'])
    assert (flag==(risk>=r['threshold'])).all() and (peak[action<=0]==0).all()
    assert (peak<=.040001).all()
    drop_tick=np.asarray(r['drop_tick'])
    early=(drop_tick>=0)&(drop_tick<=210)
    passed=np.asarray(row['passed'])
    dropped=np.asarray(row['drops'])
    np.testing.assert_array_equal(dropped,drop_tick>=0)
    np.testing.assert_array_equal(passed,~(dropped|row['invalid'])&(np.array(row['turns'])>=6)&(np.array(row['min2'])>=15)&(np.array(row['last10'])>=1))
    arrays={}
    for high in (False,True):
        group=(block>=0)&live&(flag==high)
        members=np.flatnonzero(group)
        order=np.lexsort((action[members],block[members]))
        paired=members[order].reshape(-1,2)
        np.testing.assert_array_equal(block[paired[:,0]],block[paired[:,1]])
        assert (action[paired[:,0]]==0).all() and (action[paired[:,1]]==1).all()
        arrays[high]={k:v[paired].astype(int) for k,v in [('passed',passed),('early_drop',early),('dropped',dropped)]}
    return r,arrays


def summarize(paths):
    raw=[read(p) for p in paths]
    ref=raw[0][0]
    assert len(set(r['seed'] for r,_ in raw))==len(raw)
    assert all(r['settings']==ref['settings'] and r['risk_sha256']==ref['risk_sha256'] for r,_ in raw)
    rng=np.random.default_rng(913482)
    rows=[]
    for high in (True,False):
        for metric in ('passed','early_drop','dropped'):
            matrices=[obs[high][metric] for r,obs in raw]
            ds=[m[:,1]-m[:,0] for m in matrices]
            n=sum(map(len,ds))
            count=np.concatenate(matrices,axis=0).sum(0)
            boot=sum(rng.choice(d,(10000,len(d))).sum(1) for d in ds)/n
            row=dict(warned=high,metric=metric,n_pairs=n,control=int(count[0]),treated=int(count[1]),
                     difference_pp=float(100*np.concatenate(ds).mean()),ci_pp=(100*np.quantile(boot,[.025,.975])).tolist())
            if high:
                # Under the gated deployment rule, actions for unflagged episodes
                # are identical. Weight each cohort's measured effect by alert incidence.
                incidence=[int((np.asarray(r['warning'])&np.asarray(r['eligible'])).sum()) for r,_ in raw]
                total=sum(r['n'] for r,_ in raw)
                row['estimated_gated_whole_cohort_pp']=100*sum(d.mean()*w for d,w in zip(ds,incidence))/total
            rows.append(row)
    return dict(seeds=[r['seed'] for r,_ in raw],setting=ref['settings'][1],risk_sha256=ref['risk_sha256'],rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('files',nargs='+',type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.files),indent=2,allow_nan=False))
