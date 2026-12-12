"""Classify the full cohort and reveal which failure types change after fine-tuning."""
import json
from pathlib import Path
import sys

import numpy as np
folder = Path(__file__).resolve().parent
prior = folder.parent/'第十八轮'
GROUPS = ['passed','drop','invalid','slow_only','net_or_tail_only','slow_plus_net_or_tail']


def outcomes(row):
    passed, dropped, invalid = [np.asarray(row[k], bool) for k in ('passed','drops','invalid')]
    slow = np.asarray(row['min2']) < 15
    turns = (np.asarray(row['turns']) < 6) | (np.asarray(row['last10']) < 1)
    np.testing.assert_array_equal(passed, ~(dropped|invalid|slow|turns))
    vals = np.select([dropped,invalid,slow & turns,slow,turns],[1,2,5,3,4],default=0)
    return vals.astype(int)


def quantify(seed):
    stem = 'fusion_spawnppo18_'+str(seed)
    r = json.loads((prior/(stem+'.json')).read_text())
    s = json.loads((prior/(stem+'_slow_windows.json')).read_text())
    assert r['seed']==s['seed']==seed and r['steps']==s['steps']==3000
    names = ['update_0_scan','update_12_scan']
    baseline, tuned = [next(row for row in r['rows'] if row['condition']==k) for k in names]
    a,b = outcomes(baseline),outcomes(tuned)
    transitions = np.zeros((len(GROUPS),len(GROUPS)), dtype=int)
    np.add.at(transitions,(a,b),1)
    per_group=[]
    for row, category in zip((baseline,tuned),(a,b)):
        arm=next(v for v in s['rows'] if v['condition']==row['condition'])
        ids=np.array([v['trial'] for v in arm['trials']],int)
        np.testing.assert_array_equal(np.sort(ids),np.flatnonzero(~(np.array(row['drops'])|row['invalid'])))
        fail=np.asarray(row['min2'])[ids]<15
        assert fail.sum()==arm['slow']
        minimum=np.array(row['min2'])[ids[fail]]
        per_group.append(dict(passed=int((category==0).sum()),dropped=int((category==1).sum()),
                              held_slow=int(fail.sum()),held_slow_only=int((category==3).sum()),
                              net_negative_in_worst_window=int((minimum<0).sum()),
                              worst_below_5=int((minimum<5).sum()),
                              worst_deg_quantiles=np.quantile(minimum,[.1,.5,.9]).tolist() if len(minimum) else [],
                              only_early=arm['only_before_4p2'],late_only=arm['only_from_4p2'],
                              early_and_late=arm['both']))
    return dict(seed=seed,rows=per_group,transitions=transitions.tolist())


if __name__=='__main__':
    seeds=list(map(int,sys.argv[1:]))
    report=[quantify(s) for s in seeds]
    path=folder/('专项PPO失利_%d批.json'%len(report))
    path.write_text(json.dumps(dict(groups=GROUPS,baseline_rows_tuned_columns=True,seeds=report),indent=2))
    print([(r['seed'],r['rows']) for r in report])
