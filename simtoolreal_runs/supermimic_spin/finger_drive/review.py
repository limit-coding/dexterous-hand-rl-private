import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from clearance import make_scene,distances

p=argparse.ArgumentParser()
p.add_argument('result',type=Path)
p.add_argument('meshes',type=Path)
args=p.parse_args()
result=json.loads(args.result.read_text())
z=np.load(args.result.with_suffix('.npz'))
raw=z['poses']
names=[c[0] for c in result['cases']]
w=len(names)
rows=result['rows']
sim=make_scene(args.meshes)
def trace(j):
    x=raw[:,j]
    quat=Rotation.from_matrix(x[:,18:].reshape(-1,3,3)).as_quat()
    return np.c_[x[:,:18],quat[:,[3,0,1,2]]]
for k,name in enumerate(names):
    ix=np.flatnonzero(z['passed'][k::w])*w+k
    if len(ix)==0: continue
    # CAD distances for ALL passing first episodes (25 Hz samples).
    if name in ('normal','no_palm','split_control','zero_palm_mu','no_palm_lower_mu'):
        stats=[]
        for j in ix:
            gap=distances(trace(j)[:,15:22],sim)
            stats.append((gap.min(),np.median(gap),np.mean(gap<1)))
        values=np.array(stats)
        rows[k].update(clear_2mm_in_every_frame=int(np.sum(values[:,0]>2)),
                       median_near_palm_fraction=float(np.median(values[:,2])),
                       median_of_trial_median_gap_mm=float(np.median(values[:,1])))
    if name.endswith('_smooth'):
        origin=names.index(name.removesuffix('_smooth')) if hasattr(str,'removesuffix') else names.index(name[:-7])
        pairs=ix[z['passed'][ix-k+origin]]
        if len(pairs):
            base=pairs-k+origin
            rows[k].update(paired_passes=len(pairs),
                           joint_accel_ratio=float(np.median(z['rms'][pairs]/z['rms'][base])),
                           command_change_ratio=float(np.median(z['delta'][pairs]/z['delta'][base])))
    lane=ix[np.argmin(np.abs(z['turns'][ix]-np.median(z['turns'][ix])))]
    if name in ('normal','no_palm','zero_palm_mu'):
        np.savez_compressed(args.result.with_suffix('.'+name+'.npz'),poses=trace(lane),lane=lane,angle=z['angle'][:,lane])
args.result.with_suffix('.review.json').write_text(json.dumps(result,indent=2))
