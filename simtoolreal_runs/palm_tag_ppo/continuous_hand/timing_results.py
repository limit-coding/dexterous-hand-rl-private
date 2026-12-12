"""Audit the risk-matched randomized 60-second phase trial."""
import argparse
import json
from pathlib import Path

import numpy as np
from material_results import compare


def analyze(path):
    report=json.loads(path.read_text())
    assert report['steps']==3000 and len(report['rows'])==2
    group=np.asarray(report['group'])
    slow=np.asarray(report['slow_risk'])
    flagged=np.flatnonzero(group>=0)
    order=flagged[np.argsort(slow[flagged],kind='stable')]
    blocks=order[:len(order)//2*2].reshape(-1,2)
    assert np.all(np.sort(group[blocks],axis=1)==[0,1])
    pos=np.argsort(group[blocks],axis=1)
    ids=np.take_along_axis(blocks,pos,axis=1)
    rows=[]
    for key in ['passed','drops']:
        values=np.asarray(report[key])
        rates=[float(values[group==i].mean()) for i in (0,1)]
        observed_nonflagged=int(values[group<0].sum())
        effects=compare(values[ids[:,0]],values[ids[:,1]],np.random.default_rng(170403))
        rows.append(dict(metric=key,n=[int((group==i).sum()) for i in (0,1)],
                         counts=[int(values[group==i].sum()) for i in (0,1)],rates=rates,
                         complete_pairs=len(ids),matched_effect=effects,
                         estimated_all_starts_rates=[(observed_nonflagged+r*len(order))/len(group) for r in rates]))
    result=dict(seed=report['seed'],starts=len(group),randomized=len(order),rows=rows)
    path.with_name(path.stem+'_effects.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    analyze(p.parse_args().path)
