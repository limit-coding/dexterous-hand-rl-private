"""Pool independent recovery batches or matched placement batches with seed-stratified intervals."""
import argparse
import json
from pathlib import Path

import numpy as np


def recovery(reports, rng):
    results = {}
    for key in ('post_alert_recovery', 'post_alert_drop', 'recovery_when_already_slow', 'overall_pass'):
        counts = np.array([r[key]['counts'] for r in reports])
        sizes = np.array([r[key]['sizes'] for r in reports])
        p = counts / sizes
        boot = rng.binomial(sizes, p, size=(10000,*sizes.shape)) / sizes
        diff = boot[:,:,1].mean(1) - boot[:,:,0].mean(1)
        results[key] = dict(counts=counts.sum(0).tolist(),sizes=sizes.sum(0).tolist(),
                            difference_pp=float(100*np.mean(p[:,1]-p[:,0])),
                            ci_pp=(100*np.quantile(diff,[.025,.975])).tolist())
    return results


def fixture(reports,rng):
    results = {}
    for left,right in [('tilted_tight_all','tilted_tight_yz'),('tilted_wide','tilted_tight_all'),
                       ('flat_tight_all','flat_tight_yz')]:
        effects = {}
        for key in ('passed','drops'):
            changes,counts=[],[]
            for r in reports:
                arms = {a['condition']:np.asarray(a[key],int) for a in r['rows']}
                a,b = arms[left],arms[right]
                changes.append(b-a)
                counts.append([int(a.sum()),int(b.sum())])
            repeats = np.mean([rng.choice(d,size=(10000,len(d))).mean(1) for d in changes],axis=0)
            effects[key] = dict(by_seed_counts=counts,difference_pp=float(100*np.mean(changes)),
                                ci_pp=(100*np.quantile(repeats,[.025,.975])).tolist())
        results[right+'_minus_'+left]=effects
    main=results['tilted_tight_yz_minus_tilted_tight_all']
    results['meets_prespecified_margins']=(main['passed']['ci_pp'][0]>-5 and main['drops']['ci_pp'][1]<3)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('recovery','fixture'))
    p.add_argument('out',type=Path)
    p.add_argument('inputs',nargs='+',type=Path)
    a=p.parse_args()
    reports=[json.loads(path.read_text()) for path in a.inputs]
    required=({592468,741235,397814,265093} if a.mode=='recovery' else {786431,427519})
    assert len(reports)==len(required) and {r['seed'] for r in reports}==required
    analyze=recovery if a.mode=='recovery' else fixture
    result=dict(seeds=[r['seed'] for r in reports],results=analyze(reports,np.random.default_rng(91236)))
    a.out.write_text(json.dumps(result,indent=2))
    print(result)
