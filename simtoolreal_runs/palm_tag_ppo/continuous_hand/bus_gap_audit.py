"""Associate randomized USB-clock phase with outcomes, using frozen exposure definitions."""
import argparse
import json
from pathlib import Path

import numpy as np
from paired_bus_clock import clocks


def audit(report,clock):
    trials=json.loads(report.read_text())
    trace=json.loads(clock.read_text())['optimized']
    phase=np.asarray(trials['phase'])
    _,slots=clocks(trace,phase,301)
    windows=[(.60,1.60),(1.60,3.),(3.,5.)]
    results=[]
    for start,stop in windows:
        tick=np.arange(301)*.02
        # Attribute each unusually long interval to the tick at which its delayed write was applied.
        segment=(tick>start)&(tick<=stop)
        longest=np.max([dt[segment].max(axis=0) for dt,_ in slots],axis=0)
        exposed=longest>=.08
        for row in trials['rows']:
            if row['condition'] not in ('optimized_read_write','optimized_read_write_entry',
                                        'optimized_read_write_trained','optimized_read_write_both'):
                continue
            a,b=~exposed,exposed
            results.append(dict(window_s=[start,stop],cutoff_ms=80,condition=row['condition'],
                                n=[int(a.sum()),int(b.sum())],
                                passed=[int(np.sum(np.asarray(row['passed'])[m])) for m in (a,b)],
                                dropped=[int(np.sum(np.asarray(row['drops'])[m])) for m in (a,b)]))
    dest=report.with_name(report.stem+'_clock_exposure.json')
    dest.write_text(json.dumps(dict(seed=trials['seed'],rows=results),indent=2))
    for r in results:
        if r['condition']=='optimized_read_write_entry':
            print(r)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    p.add_argument('clock',type=Path)
    args=p.parse_args()
    audit(args.report,args.clock)
