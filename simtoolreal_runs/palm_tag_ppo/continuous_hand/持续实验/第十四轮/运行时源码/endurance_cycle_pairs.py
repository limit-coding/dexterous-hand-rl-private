"""Compare cumulative successes on identical starting offsets at successive minutes."""
import argparse
import json
from pathlib import Path

import numpy as np
from endurance_progress import summarize
from material_results import compare


def paired(path):
    report=json.loads(path.read_text())
    stats=summarize(report)
    layout=np.asarray(report['layout'])
    assert [arm[0] for arm in report['arms']]==['cycle_0','cycle_1']
    drops=np.asarray(report['first_drop'])[layout]
    rng=np.random.default_rng(report['seed'])
    for i,minute in enumerate(report['minutes'],1):
        good=np.asarray(minute['cumulative_passed'])[layout]
        fell=(drops>=0)&(drops<=3000*i)
        row=stats['rows'][2*i-1]
        row['paired_passed']=compare(*good,rng)
        row['paired_dropped']=compare(*fell,rng)
        row['passed_both']=int(good.all(0).sum())
    return stats


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    a=p.parse_args()
    res=paired(a.report)
    a.report.with_name(a.report.stem+'_pairs.json').write_text(json.dumps(res,indent=2,allow_nan=False))
    print([(r['minute'],r['passed'],r['paired_passed']) for r in res['rows'] if 'paired_passed' in r])
