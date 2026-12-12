import json
from pathlib import Path
import numpy as np

folder=Path(__file__).resolve().parents[1]


def compare(inputs):
    data=[json.loads(p.read_text()) for p in inputs]
    rng=np.random.default_rng(591372)
    out=[]
    for policy in ('parent','tuned'):
        names=[f'pad{i}_{policy}' for i in (8,5,3,1)]
        for window in ('first','next'):
            for low in names[1:]:
                count=np.zeros((2,3),int)
                changes=[]
                for rep in data:
                    arms={r['condition']:r['episodes'] for r in rep['rows']}
                    medians=[]
                    for i,key in enumerate((names[0],low)):
                        w=[e['windows'][window] for e in arms[key]]
                        count[i]+=np.array([sum(v['loaded_pairs'] for v in w),sum(v['measurable_pairs'] for v in w),
                                            sum(e['drop_tick'] is not None for e in arms[key])])
                        medians.append(np.array([float(v['median_mm_s']) if v['measurable_pairs']>=5 else np.nan for v in w]))
                    paired=np.stack(medians,axis=1)
                    changes.append(paired[np.isfinite(paired).all(1)])
                effect=None
                if all(len(v)>0 for v in changes):
                    delta=[v[:,1]-v[:,0] for v in changes]
                    n=sum(map(len,delta))
                    draws=sum(rng.choice(d,(10000,len(d))).sum(1) for d in delta)/n
                    effect=dict(paired_n=n,by_seed_n=list(map(len,delta)),
                                mean_episode_median_mm_s=np.concatenate(changes).mean(0).tolist(),
                                difference_mm_s=np.concatenate(delta).mean(),ci=np.quantile(draws,[.025,.975]).tolist())
                out.append(dict(high=names[0],low=low,window=window,loaded_and_measured_and_drops=count.tolist(),
                                slip_conditioned_on_measurable_pairs=effect))
    return dict(seeds=[r['seed'] for r in data], comparisons=out)
