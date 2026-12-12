"""Describe all eligible starts and estimate treatment effects in complete randomized pairs."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def analyze(path):
    data = json.loads(path.read_text())
    eligible, warning, treated, pair, drop, passed = (
        np.asarray(data[k]) for k in ('eligible','warning','treatment','pair','drop_tick','passed'))
    outcomes = dict(passed=passed, dropped=drop>=0, dropped_in_window=(drop>=95)&(drop<=130))
    records = []
    rng = np.random.default_rng(715820)
    for alarm in (False, True):
        keep = eligible & (warning == alarm)
        ctl, tx = (np.flatnonzero(keep & (treated==value)) for value in (False,True))
        matched = []
        for ids in (ctl, tx):
            ids = ids[pair[ids]>=0]
            matched.append(ids[np.argsort(pair[ids])])
        a,b = matched
        np.testing.assert_array_equal(pair[a],pair[b])
        assert len(set(pair[a])) == len(a)
        for name, target in outcomes.items():
            delta = target[b].astype(int)-target[a].astype(int)
            up, down = (int((delta==sign).sum()) for sign in (1,-1))
            sample = rng.choice(delta,(5000,len(delta)),replace=True).mean(axis=1)
            records.append(dict(warning=alarm,outcome=name,n=[len(ctl),len(tx)],
                                events=[int(target[ctl].sum()),int(target[tx].sum())],
                                pairs=len(a),discordant=[up,down],difference_pp=100*delta.mean(),
                                paired_ci_pp=(100*np.quantile(sample,[.025,.975])).tolist(),
                                exact_p=binomtest(up,up+down).pvalue if up+down else 1.))
    result = dict(seed=data['seed'],starts=len(eligible),ineligible=int((~eligible).sum()),rows=records)
    path.with_name(path.stem+'_effects.json').write_text(json.dumps(result,indent=2))
    for row in records:
        print(row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('report',type=Path)
    analyze(parser.parse_args().report)
