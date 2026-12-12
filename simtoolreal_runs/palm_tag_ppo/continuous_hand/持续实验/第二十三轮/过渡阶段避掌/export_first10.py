"""Export the same first 500 pose samples for all initial lanes, including failures."""
from pathlib import Path
import json
import sys
import numpy as np

base=Path(sys.argv[1])
r=json.loads(base.with_suffix('.json').read_text())
with np.load(base.with_name(base.stem+'_trace.npz')) as z:
    np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,9001))
    layout=z['layout']
    pose=z['pose'][:500].copy()
dest=base.with_name(base.stem+'_first10.npz')
tmp=dest.with_suffix('.partial')
with tmp.open('wb') as stream:
    np.savez_compressed(stream,pose=pose,layout=layout,arms=[row['condition'] for row in r['rows']],seed=r['seed'])
tmp.replace(dest)
