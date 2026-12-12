"""Apply the preregistered smoothness, pace, continuity and fall criteria."""
import argparse
import json
from pathlib import Path
import numpy as np
from stroke_smoothness import motion_metrics


def analyze(report):
    data=json.loads(report.read_text())
    with np.load(report.with_name(report.stem+'_trace.npz')) as trace:
        pose,layout=trace['pose'],trace['layout']
        np.testing.assert_array_equal(trace['pose_ticks'],np.arange(1,data['steps']+1))
    rows=data['rows']
    baseline=rows[0]
    field='warp_strength' if 'warp_strength' in baseline else 'sigma_cycle'
    assert baseline[field]==0.
    out=[]
    for i,row in enumerate(rows[1:],1):
        shared=np.asarray(baseline['passed']) & row['passed']
        before,after=(motion_metrics(pose[:,layout[j,shared]],start_tick=300) for j in (0,i))
        velocity='mean_forward_deg_s'
        sd='speed_sd_deg_s'
        pace=after[velocity].mean()/before[velocity].mean()
        change=after[sd].mean()/before[sd].mean()-1.
        passed=sum(row['passed'])
        drops=sum(row['drops'])
        accepted=(passed>=sum(baseline['passed'])-2 and drops<=sum(baseline['drops'])+1 and pace>=.95 and change<=-.05)
        out.append(dict(parameter=field,level=row[field],restore_range=row.get('restore_range',False),n_shared=int(shared.sum()),passed=passed,drops=drops,
                        accepted=bool(accepted),speed_ratio=float(pace),sd_change=float(change),
                        sd_before=before[sd].mean(),sd_after=after[sd].mean(),
                        backwards_percent=[100*v['backwards_fraction'].mean() for v in (before,after)]))
    eligible=[r for r in out if r['accepted']]
    best=min(eligible,key=lambda r:r['sd_change']) if eligible else None
    report.with_name(report.stem+'_selection.json').write_text(json.dumps(dict(seed=data['seed'],rows=out,selected=best),indent=2))
    print(out,'selected',best)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    analyze(p.parse_args().report)
