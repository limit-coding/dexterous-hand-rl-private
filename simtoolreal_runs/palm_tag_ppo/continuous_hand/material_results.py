"""Audit the paired material perturbation, separating dropped cubes from retained slow strokes."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest


def compare(x,y,rng):
    change=y.astype(int)-x.astype(int)
    plus,minus=int((change>0).sum()),int((change<0).sum())
    boot=rng.choice(change,(5000,len(x))).mean(axis=1)
    return dict(gain=plus,loss=minus,difference_pp=100*change.mean(),
                ci_pp=(100*np.quantile(boot,[.025,.975])).tolist(),
                p=binomtest(plus,plus+minus).pvalue if plus+minus else 1.)


def analyze(path):
    source=json.loads(path.read_text())
    groups={(v['steady_adjustment'],v['palm_scale']): v for v in source['rows']}
    results=[]
    for (adj,scale),row in groups.items():
        base=groups[adj,1.]
        passed=np.asarray(row['passed'])
        drops=np.asarray(row['drops'])
        intact=~drops & ~np.asarray(row['invalid'])
        min2=np.asarray(row['min2'])
        rng=np.random.default_rng(923860)
        results.append(dict(adjusted=adj,material=row['palm_material'],palm_scale=scale,
                            passed=int(passed.sum()),drops=int(drops.sum()),
                            intact_below_15=int((intact & (min2<15)).sum()),
                            median_min2_intact=float(np.median(min2[intact])),
                            pass_vs_original_material=compare(np.asarray(base['passed']),passed,rng),
                            drop_vs_original_material=compare(np.asarray(base['drops']),drops,rng)))
    path.with_name(path.stem+'_effects.json').write_text(json.dumps(dict(seed=source['seed'],rows=results),indent=2))
    for r in results:
        print(r['adjusted'],r['material'],r['passed'],r['drops'],r['intact_below_15'],round(r['median_min2_intact'],2),r['pass_vs_original_material'])


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    analyze(p.parse_args().report)
