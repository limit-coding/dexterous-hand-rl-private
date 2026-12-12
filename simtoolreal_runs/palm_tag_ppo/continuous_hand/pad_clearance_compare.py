"""Count pad trials that rotate for a minute while staying clear of palm and camera."""
import argparse
import json
from pathlib import Path
import numpy as np

NAMES=('cycle_0_pad_quantized','cycle_1_combined','cycle_1_pad_quantized')


def evaluate(paths, names=NAMES, comparisons=None, steps=3000):
    if comparisons is None:
        comparisons = ((NAMES[0], NAMES[2]), (NAMES[1], NAMES[2]))
    tests=[]
    for path in paths:
        r=json.loads(path.read_text())
        g=json.loads(path.with_name(path.stem+'_successful_poses_clearance.json').read_text())
        assert r.get('split', True) and r['steps']==steps and r['seed']==g['seed']
        arms=np.asarray(g['arms'], dtype=str)
        assert set(arms)<=set(names)
        rows={}
        for row in r['rows']:
            key=row['condition']
            if key not in names:
                continue
            take=arms==key
            ids=np.asarray(g['trials'],int)[take]
            good=np.asarray(row['passed'],bool)
            np.testing.assert_array_equal(np.sort(ids),np.flatnonzero(good))
            gap=np.full(r['n'],np.nan)
            gap[ids]=np.asarray(g['minimum_mm'])[take]
            rows[key]=dict(passed=good,clear_1mm=gap>1.,intersects_1mm=gap< -1.)
        tests.append(rows)
    counts={k:{v:sum(int(t[k][v].sum()) for t in tests) for v in tests[0][k]} for k in names}
    rng=np.random.default_rng(874329)
    pairs=[]
    for a,b in comparisons:
        diffs=[t[b]['clear_1mm'].astype(int)-t[a]['clear_1mm'].astype(int) for t in tests]
        boot=np.concatenate([rng.choice(d,(12000,len(d))) for d in diffs],axis=1).mean(1)
        pairs.append(dict(left=a,right=b,difference_pp=100*np.concatenate(diffs).mean(),
                          ci_pp=(100*np.quantile(boot,[.025,.975])).tolist()))
    return dict(sources=[p.name for p in paths],starts=sum(len(t[names[0]]['passed']) for t in tests),
                counts=counts,paired_clearance=pairs)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('reports',type=Path,nargs='+')
    a=p.parse_args()
    a.output.write_text(json.dumps(evaluate(a.reports),indent=2,allow_nan=False))
