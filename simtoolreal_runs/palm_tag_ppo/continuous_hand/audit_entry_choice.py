"""Check the executed selector and evaluate fixed, hand-selected and shuffled openings."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from entry_choice import choose


def audit(path,model_path):
    report=json.loads(path.read_text())
    model=json.loads(model_path.read_text())
    assert report['mode']=='validate' and report['seed']!=model['train_seed']
    with np.load(path.with_name(path.stem+'_trace.npz')) as z:
        layout,choice,tilt=z['layout'],z['choices'],z['tilt']
        frames,live=z['decision_frames'],z['decision_live']
    chosen,sham=(report['arms'].index(name) for name in ('chosen','shuffled'))
    actual=choice[layout[chosen]]
    np.testing.assert_array_equal(actual,choose(model,frames[layout[chosen]]))
    np.testing.assert_array_equal(np.sort(actual),np.sort(choice[layout[sham]]))
    for g in range(3):
        assert (choice[layout[g]]==g).all()
    best=model['best_fixed']
    passed=np.asarray(report['passed'])[layout]
    drops=np.asarray(report['drops'])[layout]
    stats=[]
    for name,keep in [('all',np.ones(len(tilt),bool)),('flat',~tilt),('tilted',tilt)]:
        by_arm=[dict(arm=arm,n=int(keep.sum()),passed=int(p[keep].sum()),drops=int(d[keep].sum()))
                for arm,p,d in zip(report['arms'],passed,drops)]
        comparisons=[]
        for ref in (best,sham):
            for metric,val in [('passed',passed),('drops',drops)]:
                diff=val[chosen,keep].astype(int)-val[ref,keep].astype(int)
                plus,minus=int((diff==1).sum()),int((diff==-1).sum())
                boot=np.random.default_rng(23583).choice(diff,(5000,len(diff))).mean(1)
                comparisons.append(dict(reference=report['arms'][ref],metric=metric,plus=plus,minus=minus,
                                        delta_pp=100*diff.mean(),ci_pp=(100*np.quantile(boot,[.025,.975])).tolist(),
                                        exact_p=binomtest(plus,plus+minus).pvalue if plus+minus else 1.))
        stats.append(dict(stratum=name,by_arm=by_arm,comparisons=comparisons,
                          fixed_pass_count_hist=np.bincount(passed[:3,keep].sum(0),minlength=4).tolist()))
    data=dict(seed=report['seed'],n=report['n'],fixed=report['arms'][best],selected=np.bincount(actual,minlength=3).tolist(),
              alive_at_decision=live[layout].sum(1).tolist(),strata=stats)
    path.with_name(path.stem+'_audit.json').write_text(json.dumps(data,indent=2))
    print(stats[0],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    p.add_argument('model',type=Path)
    a=p.parse_args()
    audit(a.report,a.model)
