"""Score the 32 fixed-X lanes in the matched 96-lane, 60-second probe."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
path=Path(sys.argv[1])
trace=np.load(path)
pos=trace['qpos'][:,::3]
alive=trace['valid'][:,::3]
dropped=trace['drops'][::3]
assert pos.shape[:2] == (3000,32)
assert np.allclose(trace['command'][:,::3], [1,0,0])
q=pos[...,18:22][...,[1,2,3,0]]
r=Rotation.from_quat(q.reshape(-1,4))
delta=(r[32:]*r[:-32].inv()).as_rotvec().reshape(2999,32,3)[...,0]
delta=np.where(alive[1:] & alive[:-1],delta,0)
cumulative=np.pad(delta.cumsum(axis=0),((1,0),(0,0)))
lag=round(2/float(trace['dt']))
slow=(cumulative[lag:]-cumulative[:-lag]<np.deg2rad(15)) & alive[lag:] & alive[:-lag]
passed=~slow.any(0) & ~dropped & alive[-1]
metrics={'epoch':int(sys.argv[2]),'episodes':32,'passed':int(passed.sum()),'drops':int(dropped.sum()),
         'median_turns':round(float(np.median(cumulative[-1]/(2*np.pi))),3)}
print(json.dumps(metrics),flush=True)
