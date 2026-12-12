"""Audit the ten-second allocation and examine binary outcomes and steady speed by trial."""
import argparse
import json
from pathlib import Path
import numpy as np
from material_results import compare
from stroke_smoothness import motion_metrics


def analyze(path):
    r=json.loads(path.read_text())
    group,qual,pair,ok,drops=(np.asarray(r[k]) for k in ('group','qualified','pair','passed','drops'))
    subset=[qual & (group==i) for i in (0,1)]
    ids=[]
    for s in subset:
        a=np.flatnonzero(s & (pair>=0))
        ids.append(a[np.argsort(pair[a])])
    np.testing.assert_array_equal(pair[ids[0]],pair[ids[1]])
    assert np.all(~ok|qual)
    rng=np.random.default_rng(17382)
    result=dict(seed=r['seed'],qualified=[int(s.sum()) for s in subset],pairs=len(ids[0]))
    for name,outcome in [('passed',ok),('drops',drops)]:
        effect=compare(outcome[ids[0]],outcome[ids[1]],rng)
        result[name]=dict(counts=[int(outcome[s].sum()) for s in subset],matched=effect)
    with np.load(path.with_name(path.stem+'_trace.npz')) as z:
        pose=z['pose']
        delta=z['rotation']
    c=np.vstack([np.zeros(len(group)),np.rad2deg(delta[:500].astype(float)).cumsum(0)])
    np.testing.assert_allclose((c[100:]-c[:-100]).min(0),r['min2_at_10'],atol=1.e-7)
    metrics={name:np.full(len(group),np.nan) for name in ('mean_forward_deg_s','speed_sd_deg_s','backwards_fraction')}
    success=np.flatnonzero(ok)
    for chunk in np.array_split(success,max(1,int(np.ceil(len(success)/64)))):
        vals=motion_metrics(pose[:,chunk],start_tick=550)
        for name,dest in metrics.items():
            dest[chunk]=vals[name]
    picks=rng.integers(len(ids[0]),size=(5000,len(ids[0])))
    for name,v in metrics.items():
        a,b=(v[t] for t in ids)
        means=[float(np.nanmean(v[s])) for s in subset]
        ratio=np.nanmean(b[picks],axis=1)/np.nanmean(a[picks],axis=1)
        result[name]=dict(means=means,ratio=means[1]/means[0],paired_block_ratio_ci=np.quantile(ratio,[.025,.975]).tolist())
    result['meets_point_targets']=bool(result['speed_sd_deg_s']['ratio']<=.95 and result['mean_forward_deg_s']['ratio']>=.95
                                       and result['passed']['matched']['difference_pp']>=-3. and result['drops']['matched']['difference_pp']<=1.)
    path.with_name(path.stem+'_effects.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    analyze(p.parse_args().report)
