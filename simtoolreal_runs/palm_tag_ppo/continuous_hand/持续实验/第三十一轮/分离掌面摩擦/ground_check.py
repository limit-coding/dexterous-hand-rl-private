"""Check whether the duplicate ground collision could participate before a trial ended."""
from pathlib import Path
import sys,json
import numpy as np

p=Path(sys.argv[1])
r=json.loads(p.read_text())
with np.load(p.with_name(p.stem+'_trace.npz')) as z:
    pose=z['pose']
    ids=z['layout']
    np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,3001))
minima=[]
for arm,row in enumerate(r['rows']):
    assert not any(row['invalid'])
    limits=np.array(row['first_drop_tick'])
    limits=np.where(limits>0,limits,3000)
    assert (limits>=1).all()
    # A rotating rigid cube fits within a sphere of radius sqrt(3)*27 mm.
    zmin=[]
    for lane,last in zip(ids[arm],limits):
        path=pose[:last,lane,2]
        zmin.append(1000*float(np.min(path))-27*np.sqrt(3))
    minima.append(float(min(zmin)))
assert min(minima)>2.,minima
p.with_name(p.stem+'_ground.json').write_text(json.dumps(dict(seed=r['seed'],floor_clearance_lower_bound_mm=minima,includes_first_drop=True)))
