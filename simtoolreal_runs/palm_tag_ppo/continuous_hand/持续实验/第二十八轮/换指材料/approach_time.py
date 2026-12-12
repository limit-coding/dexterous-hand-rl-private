"""Measure warning lead along the final uninterrupted approach to the fixed palm."""
from pathlib import Path
import json
import sys
import numpy as np
from gap_motion import gap
folder=Path(__file__).resolve().parent
def measure(labels):
    names=['thumb_low_ring_high','thumb_high_ring_low']
    results={}
    for a,name in enumerate(names):
        batches=[]
        for lab in labels:
            with np.load(folder/f'首次近掌_{lab}_{name}.npz') as z:
                indices,ticks=z['trials'],z['ticks']
            with np.load(folder/f'fusion_uneven27_{lab}_handoff12.npz') as z:
                assert list(z['names'])==names
                poses=z['pose'][:,a]
            leads=[]
            for i,tick in zip(indices,ticks,strict=True):
                # Include tick 210, the last fully qualified landmark sample.
                dist=np.array([gap(p[:3],p[3:]) for p in poses[209:tick,i]])
                assert dist[0]>1 and dist[-1]<=1 and np.all(dist[:-1]>1)
                row=[]
                for level in [4.,10.]:
                    prev=np.flatnonzero(dist>level)
                    begin=prev[-1]+1 if len(prev) else 0
                    row.append((len(dist)-1-begin)*20)
                leads.append(row)
            batches.append(np.array(leads))
        v=np.concatenate(batches)
        assert np.all(v[:,0]<=v[:,1])
        results[name]=dict(n=len(v),levels_mm=[4,10],median_lead_ms=np.median(v,axis=0).tolist(),
                           quartiles_ms=np.quantile(v,[.25,.75],axis=0).tolist(),
                           at_least_100ms=(v>=100).sum(0).tolist(),
                           at_least_100ms_by_seed=[(x>=100).sum(0).tolist() for x in batches])
    (folder/f'近掌连续预警时长_{labels}.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    measure(sys.argv[1])
