"""Attribute changes in minute qualification before and after the learned rhythm starts."""
import argparse
import json
from pathlib import Path
import numpy as np


def audit(paths):
    seeds=[]
    counts={}
    paired=[]
    for path in paths:
        raw=json.loads(path.read_text())
        timing=json.loads(path.with_name(path.stem+'_first_loss.json').read_text())
        assert raw['seed']==timing['seed']
        seeds.append(raw['seed'])
        records=[]
        for row,when in zip(raw['rows'],timing['rows']):
            name=row['condition']
            assert name==when['condition']
            drop,slow=[np.asarray(when[k],int) for k in ('drop_tick','first_slow_tick')]
            np.testing.assert_array_equal(drop>=0,row['drops'])
            failure=np.minimum(np.where(drop<0,3001,drop),np.where(slow<0,3001,slow))
            # A terminal speed/turn failure without a prior drop or slow window qualifies until 60 s.
            passed=np.asarray(row['passed'])
            failure=np.where((failure==3001)&~passed,3000,failure)
            np.testing.assert_array_equal(failure>3000,passed)
            totals=counts.setdefault(name,dict(n=0,eligible_at_4s=0,passed=0,drop_intervals=[0]*4,
                                               first_failure_intervals=[0]*4,slow_after4_first=0))
            totals['n']+=len(passed)
            totals['eligible_at_4s']+=int((failure>200).sum())
            totals['passed']+=int(passed.sum())
            for k,(a,b) in enumerate(zip((0,200,250,500),(200,250,500,3000))):
                totals['drop_intervals'][k]+=int(((drop>a)&(drop<=b)).sum())
                totals['first_failure_intervals'][k]+=int(((failure>a)&(failure<=b)).sum())
            totals['slow_after4_first']+=int((slow>200).sum())
            records.append((failure,passed))
        if len(records)==2:
            both=(records[0][0]>200)&(records[1][0]>200)
            paired.append(dict(seed=raw['seed'],jointly_eligible_at_4s=int(both.sum()),
                               original_passed=int(records[0][1][both].sum()),trained_passed=int(records[1][1][both].sum())))
    return dict(seeds=seeds,bins_seconds=[0,4,5,10,60],counts=counts,shared_4s=paired)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('reports',type=Path,nargs='+')
    a=p.parse_args()
    output=audit(a.reports)
    a.out.write_text(json.dumps(output,indent=2,allow_nan=False))
    print(output)
