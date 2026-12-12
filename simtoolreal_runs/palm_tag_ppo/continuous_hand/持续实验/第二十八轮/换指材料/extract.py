"""Export only the two equal-mean friction groups up to the twelve-second landmark."""
import json
from pathlib import Path
import sys
import numpy as np

names = ['thumb_low_ring_high', 'thumb_high_ring_low']
path = Path(sys.argv[1])
data = json.loads(path.read_text())
assert data['steps']==3000
with np.load(path.with_name(path.stem+'_trace.npz')) as z:
    np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,3001))
    ids = [z['layout'][next(i for i,r in enumerate(data['rows']) if r['condition']==name)] for name in names]
    pose = z['pose'][:600,np.asarray(ids)]
assert pose.shape==(600,2,data['n'],7)
out = path.with_name(path.stem+'_handoff12.npz')
tmp = out.with_suffix('.partial')
with tmp.open('wb') as f:
    np.savez_compressed(f,pose=pose,names=names,seed=data['seed'])
tmp.replace(out)
