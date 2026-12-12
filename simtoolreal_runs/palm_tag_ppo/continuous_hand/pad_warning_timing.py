"""Check warning lead time and persistence on the two untouched early-drop cohorts."""
import json
from pathlib import Path

import numpy as np
from pad_start_prediction import dataset,probability


def assess(folder,model):
    checks=json.loads(model.read_text())['checks']
    stats=[]
    for seed in (817635,629473):
        path=folder/f'fusion_padobserver14_{seed}.json'
        with np.load(path.with_name(path.stem+'_hand.npz')) as z:
            alive=z['alive']
            times=z['ticks']
        outcome=np.asarray(json.loads(path.read_text())['rows'][0]['drops'],bool)
        assert not np.any(~alive[-1]&~outcome)
        flags=[]
        for spec in checks:
            tick=spec['tick']
            index,=np.flatnonzero(times==tick)
            x,_,d=dataset(path,tick)
            np.testing.assert_array_equal(outcome[alive[index]],d)
            alarm=np.zeros(len(outcome),bool)
            alarm[alive[index]]=probability(x,spec['risk'])>=spec['threshold']
            assert alarm.sum()==sum(spec['tests'][(817635,629473).index(seed)][k] for k in ('true_alerts','false_alerts'))
            flags.append(alarm)
        for label,flag,at in [('early',flags[0],60),('later',flags[1],80),('both',flags[0]&flags[1],80)]:
            ids=np.flatnonzero(flag&outcome)
            # Death is observed on a 100 ms grid, with a final outcome at 4.2 s.
            # The most recent live observation is a conservative bound on available time.
            last_live=np.max(np.where(alive[:,ids],times[:,None],-1),axis=0)
            lower=(last_live-at)*.02
            assert (lower>=0).all()
            stats.append(dict(seed=seed,rule=label,start_s=at*.02,starts=len(outcome),drops=int(outcome.sum()),
                              correct=len(ids),false=int((flag&~outcome).sum()),
                              at_least_400ms=int((lower>=.4).sum()),at_least_800ms=int((lower>=.8).sum()),
                              lower_bound_s=lower.tolist()))
    return stats


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    stats=assess(a.data,a.model)
    a.out.write_text(json.dumps(stats,indent=2,allow_nan=False))
    for rule in ('early','later','both'):
        chosen=[r for r in stats if r['rule']==rule]
        print(rule,{k:sum(r[k] for r in chosen) for k in ('correct','false','at_least_400ms','at_least_800ms')})
