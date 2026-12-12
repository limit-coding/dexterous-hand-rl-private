"""Summarize two fixed-seed encoder timing replications on matched initial placements."""
import argparse
import json
from pathlib import Path
import numpy as np


def analyze(paths):
    reports=[json.loads(p.read_text()) for p in paths]
    assert len(paths)==2 and {v['seed'] for v in reports}=={386142,751934}
    rng=np.random.default_rng(64728)
    out={}
    for a,b in [('clean','smooth_replay'),('regular','smooth_replay'),('smooth_replay','original_replay'),
                ('smooth_replay','smooth_predict')]:
        results={}
        for k in ('passed','drops'):
            counts,changes=[],[]
            for r in reports:
                rows={v['condition']:np.asarray(v[k],int) for v in r['rows']}
                counts.append([int(rows[a].sum()),int(rows[b].sum())])
                changes.append(rows[b]-rows[a])
            boots=np.mean([rng.choice(v,(10000,len(v))).mean(1) for v in changes],0)
            results[k]=dict(counts=counts,difference_pp=float(100*np.mean(changes)),
                            ci_pp=(100*np.quantile(boots,[.025,.975])).tolist())
        out[b+'_minus_'+a]=results
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('paths',nargs=2,type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(analyze(a.paths),indent=2))
