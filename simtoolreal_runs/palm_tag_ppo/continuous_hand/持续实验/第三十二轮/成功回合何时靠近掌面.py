"""Partition strict successes by early and late proximity to either rigid fixed surface."""
import json
from pathlib import Path
import numpy as np

out=Path(__file__).resolve().parent
old=out.parent/'第三十一轮'
groups=['stock','dual_normal','normal_only','unsupported']
records={k:[] for k in groups}
for lab,s in [('A',569381),('B',739214)]:
    stem='fusion_friction31_'+lab
    r=json.loads((old/(stem+'.json')).read_text())
    g=json.loads((old/(stem+'_successful_poses_clearance.json')).read_text())
    assert r['seed']==g['seed']==s and r['n']==128
    edges=g['near_tick_edges']
    assert edges==[0,30,100,200,500,3000]
    for i,row in enumerate(r['rows']):
        name=row['condition']
        assert name==groups[i]
        ids=np.flatnonzero(np.asarray(g['arms'])==name)
        trial=np.asarray(g['trials'])[ids]
        np.testing.assert_array_equal(np.sort(trial),np.flatnonzero(row['passed']))
        counts=np.asarray(g['near_ticks_per_bin'])[ids]
        assert np.all(counts>=0) and np.all(counts<=np.diff(edges))
        near0=counts[:,:-1].sum(1)>0
        near1=counts[:,-1]>0
        np.testing.assert_array_equal(near0|near1,np.asarray(g['minimum_mm'])[ids]<=1.)
        records[name].extend(dict(seed=s,trial=int(t),early=bool(early),late=bool(late),
            near_seconds_first10=float(ce/50),near_seconds_last50=float(cl/50))
            for t,early,late,ce,cl in zip(trial,near0,near1,counts[:,:-1].sum(1),counts[:,-1],strict=True))
summary={}
for name,items in records.items():
    e,l=np.array([[v['early'],v['late']] for v in items]).T
    seconds=np.array([[v['near_seconds_first10'],v['near_seconds_last50']] for v in items])
    summary[name]=dict(starts=256,strict=len(e),always_clear=int((~e&~l).sum()),early_only=int((e&~l).sum()),
        late_only=int((~e&l).sum()),both=int((e&l).sum()),clear_after_10s=int((~l).sum()),
        by_seed_clear_after_10s=[sum(v['seed']==s and not v['late'] for v in items) for s in [569381,739214]],
        mean_near_seconds=seconds.mean(0).tolist(),median_near_seconds=np.median(seconds,axis=0).tolist(),
        p90_near_seconds=np.quantile(seconds,.9,axis=0).tolist())
    assert sum(summary[name][k] for k in ['always_clear','early_only','late_only','both'])==len(items)
(out/'掌面间隙前十秒与后五十秒.json').write_text(json.dumps(dict(threshold_mm=1,split_seconds=10,summary=summary,records=records),indent=2,allow_nan=False))
print(summary)
