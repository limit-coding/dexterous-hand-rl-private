"""Summarize approaches while retaining independent rollouts as sampling units."""
import argparse
import json
from pathlib import Path
import numpy as np


def summarize(paths):
    rows=[]
    data=[json.loads(p.read_text()) for p in paths]
    for arm in sorted({r['arm'] for d in data for r in d['rows']}):
        cases=[r for d in data for r in d['rows'] if r['arm']==arm]
        frames=np.sum([r['frames_near'] for r in cases],axis=0)
        for low,high in [(0,200),(200,9000)]:
            groups=[[e for e in r['events'] if low<e['tick']<=high] for r in cases]
            events=[e for group in groups for e in group]
            if not events:
                continue
            shift=np.array([e['center_closing_mm'] for e in events])
            angle=np.array([e['rotation_closing_mm'] for e in events])
            by_trial=[np.mean([e['center_closing_mm']>e['rotation_closing_mm'] for e in g]) for g in groups if g]
            rows.append(dict(arm=arm,phase='first_4s' if not low else 'after_4s',successes=len(cases),
                             all_time_near_frames=frames.tolist(),represented_trials=len(by_trial),
                             excursions=len(events),translation_dominant=int((shift>angle).sum()),
                             equal_trial_mean=float(np.mean(by_trial)),
                             lead_gap_median_mm=float(np.median([e['lead_gap_mm'] for e in events])),
                             center_median_mm=float(np.median(shift)),rotation_median_mm=float(np.median(angle)),
                             displacement_median_mm=np.median([e['displacement_mm'] for e in events],axis=0).tolist()))
    return dict(files=[p.name for p in paths],rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('inputs',nargs='+',type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.inputs),indent=2,allow_nan=False))
