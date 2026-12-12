"""Summarize observed minutes, retaining the original cohort as the denominator."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(data):
    n,seed=data['n'],data['seed']
    bins=len(data['minutes'])
    assert data['seconds']==60*bins
    layout=np.asarray(data['layout'])
    assert layout.shape==(len(data['arms']),n)
    np.testing.assert_array_equal(np.sort(layout.ravel()),np.arange(layout.size))
    first_drop=np.asarray(data['first_drop'])
    first_end=np.asarray(data['first_end'])
    live_good=np.ones(layout.size,bool)
    counts=[]
    for minute,record in enumerate(data['minutes'],1):
        turn,tail,worst,segment=[np.asarray(record[k]) for k in ('turns','last10','min2','segment_turns')]
        ended=(first_end>=0)&(first_end<=minute*3000)
        dropped=(first_drop>=0)&(first_drop<=minute*3000)
        passed=~ended&(segment>=6)&(tail>=1)&(worst>=15)&~dropped
        np.testing.assert_array_equal(passed,record['passed'])
        qualified=passed & live_good
        np.testing.assert_array_equal(qualified,record['cumulative_passed'])
        for arm,lanes in zip(data['arms'],layout):
            lost=live_good[lanes]&~qualified[lanes]
            med=float(np.median(turn[lanes][qualified[lanes]])) if qualified[lanes].any() else None
            counts.append(dict(model=arm[0],radius_mm=arm[1],minute=minute,passed=int(qualified[lanes].sum()),
                               total_dropped=int(dropped[lanes].sum()), newly_disqualified=int(lost.sum()),
                               newly_disqualified_ended=int((lost&ended[lanes]).sum()),
                               newly_disqualified_intact=int((lost&~ended[lanes]).sum()),
                               median_net_turns_in_successes=med))
        live_good=qualified
    return dict(seed=seed,n=n,verified_seconds=data['seconds'],rows=counts)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('out',type=Path)
    a=parser.parse_args()
    r=summarize(json.loads(a.input.read_text()))
    a.out.write_text(json.dumps(r,indent=2,allow_nan=False))
    print(r['rows'][-4:])
