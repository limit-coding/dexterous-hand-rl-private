"""Bound floor clearance throughout each original three-minute trajectory, including the first drop step."""
import json,sys
from pathlib import Path
import numpy as np
p=Path(sys.argv[1])
r=json.loads(p.with_suffix('.json').read_text())
m=json.loads(p.with_name(p.name+'_180s.json').read_text())
with np.load(str(p)+'_trace.npz') as z:
    np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,9001))
    ids=z['layout']
    pose=z['pose']
first=np.asarray(m['first_drop'])
dist=[]
for lanes in ids:
    low=[]
    for j in lanes:
        last=first[j] if first[j]>0 else 9000
        low.append(float(1000*pose[:last,j,2].min()-27*np.sqrt(3)))
    dist.append(min(low))
assert min(dist)>2,dist
p.with_name(p.name+'_ground.json').write_text(json.dumps(dict(seed=r['seed'],min_bound_mm=dist,steps=9000)))
