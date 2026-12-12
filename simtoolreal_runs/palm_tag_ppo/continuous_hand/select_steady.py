"""Rank steady target changes by paired near-palm time without sacrificing short-screen success."""
import argparse
import json
from pathlib import Path
import numpy as np
from palm_clearance import mesh_gaps


def evaluate(report_path, output):
    report=json.loads(report_path.read_text())
    with np.load(report_path.with_name(report_path.stem+'_trace.npz')) as z:
        selection=z['pose_ticks']>210
        pose=z['pose'][selection]
        layout=z['layout']
    rows=report['rows']
    passed=np.asarray([r['passed'] for r in rows])
    drops=np.asarray([r['drops'] for r in rows])
    lens=passed.sum(1)
    gaps=[]
    for r,lane in zip(rows,layout):
        gaps.append(mesh_gaps(pose[:,lane],np.array(r['passed'])))
    rate=np.array([(g<=2.).mean(0) for g in gaps])
    eligible=[]
    records=[]
    for i,r in enumerate(rows):
        shared=passed[i]&passed[0]
        delta=rate[i,shared]-rate[0,shared]
        assert delta.size>0
        means=[float(rate[j,shared].mean()) for j in (0,i)]
        rng=np.random.default_rng(987612)
        boot=rng.choice(delta,size=(5000,len(delta)),replace=True).mean(1)
        rec=dict(adjustment=r['adjustment'],passed=int(lens[i]),drops=int(drops[i].sum()),shared=int(shared.sum()),
                 baseline_near=means[0],tested_near=means[1],paired_change=float(delta.mean()),
                 paired_interval=np.quantile(boot,[.025,.975]).tolist(),
                 all_passed_near=float(rate[i,passed[i]].mean()),rescued=int((passed[i]&~passed[0]).sum()),
                 lost=int((~passed[i]&passed[0]).sum()))
        records.append(rec)
        if i and lens[i]>=lens[0]-1 and drops[i].sum()<=drops[0].sum()+1 and delta.mean()<0:
            eligible.append(rec)
    best=min(eligible,key=lambda r:(r['paired_change'],-r['passed'])) if eligible else None
    data=dict(source=report_path.name,first_included_time_s=float((np.flatnonzero(selection)[0]+1)*
              (report['steps']/len(selection))*.02),rows=records,adjustment=best['adjustment'] if best else None)
    output.write_text(json.dumps(data,indent=2))
    print([(r['adjustment'],r['passed'],r['drops'],round(r['paired_change']*100,2)) for r in records],
          'selected',data['adjustment'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    evaluate(args.report,args.output)
