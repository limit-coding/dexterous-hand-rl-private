"""Independently check task scores from the cube's world-frame orientation trace."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser()
p.add_argument('trace',type=Path)
p.add_argument('--old',action='store_true')
p.add_argument('--example',type=Path)
args=p.parse_args()
z=np.load(args.trace)
pos=z['qpos']
if args.old:pos=pos[:,::3]
steps,n=pos.shape[:2]
assert steps==3000
q=pos[..., [19,20,21,18]]
q=np.concatenate([np.broadcast_to([0.,0.,0.,1.],(1,n,4)),q],0)
rot=Rotation.from_quat(q.reshape(-1,4))
inc=(rot[n:]*rot[:-n].inv()).as_rotvec().reshape(steps,n,3)[...,0]
if args.old:
    valid=z['valid'][:,::3]
    dropped=z['drops'][::3]
    inc*=valid
    survived=~dropped & valid[-1]
else:
    # The trace logger can include states following a drop; only validate successful lanes.
    survived=z['passed']
cum=np.vstack((np.zeros(n),np.cumsum(inc,axis=0)))
turns=cum[-1]/(2*np.pi)
tail=(cum[-1]-cum[-501])/(2*np.pi)
window=(cum[100:]-cum[:-100]).min(0)*180/np.pi
passed=survived & (turns>=6) & (tail>=1)&(window>=15.)
if not args.old:
    np.testing.assert_array_equal(passed,z['passed'])
    np.testing.assert_allclose(turns[passed],z['total'][passed],atol=.001)
    np.testing.assert_allclose(tail[passed],z['tail'][passed],atol=.001)
result=dict(episodes=n,passed=int(passed.sum()))
if args.old:
    result.update(drops=int(dropped.sum()),median_turns=float(np.median(turns)),median_tail=float(np.median(tail)))
if args.example:
    success=np.flatnonzero(passed);i=int(success[np.argmin(abs(turns[success]-np.median(turns[success])))])
    result['video']=dict(lane=i,total_turns=float(turns[i]),last_10s_turns=float(tail[i]),min_2s_deg=float(window[i]))
    np.savez_compressed(args.example,qpos=pos[:,i],cum=cum[1:,i]/(2*np.pi),dt=.02)
print(json.dumps(result,indent=2))
