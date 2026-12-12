"""Pool independently seeded replications with matched, seed-stratified resampling."""
import argparse
import json
from pathlib import Path

import numpy as np

from constrained_stroke_results import analyze


def pool(paths, seeds):
    trials = [json.loads(p.read_text()) for p in paths]
    assert len(trials)==len(set(seeds))==2 and {r['seed'] for r in trials}==set(seeds)
    rng = np.random.default_rng(916337)
    checks = [analyze(r,rng) for r in trials]
    assert all((c['n'],c['radius_mm'])==(checks[0]['n'],checks[0]['radius_mm']) for c in checks)
    names = [v['condition'] for v in checks[0]['rows']]
    assert all([v['condition'] for v in c['rows']]==names for c in checks)
    rows = []
    for i,name in enumerate(names):
        rows.append(dict(condition=name,**{k:sum(c['rows'][i][k] for c in checks)
                    for k in ['passed','dropped','intact_slow','intact_low_turns','intact_low_tail']}))
    effects = []
    for pair in checks[0]['contrasts']:
        a,b = [names.index(pair[side]) for side in ('left','right')]
        contrast = dict(left=names[a],right=names[b])
        for k in ['passed','drops']:
            changes = []
            for trial in trials:
                r = trial.get('rows',trial.get('ranking'))
                changes.append(np.asarray(r[b][k],int)-np.asarray(r[a][k],int))
            boot = np.array([rng.choice(d,(12000,len(d))).mean(1) for d in changes]).mean(0)
            contrast[k] = dict(by_seed_pp=(100*np.mean(changes,axis=1)).tolist(),
                               difference_pp=100*float(np.mean(changes)),ci_pp=(100*np.quantile(boot,[.025,.975])).tolist(),
                               gains=int((np.asarray(changes)>0).sum()),losses=int((np.asarray(changes)<0).sum()))
        effects.append(contrast)
    return dict(seeds=[r['seed'] for r in trials],n=sum(r['n'] for r in trials),radius_mm=trials[0]['radius_mm'],
                rows=rows,contrasts=effects)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seeds',nargs=2,type=int,required=True)
    p.add_argument('out',type=Path)
    p.add_argument('paths',type=Path,nargs=2)
    a=p.parse_args()
    result=pool(a.paths,a.seeds)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result['rows'],result['contrasts'])
