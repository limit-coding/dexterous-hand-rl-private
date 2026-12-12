"""Integrate future world-X rotations from saved quaternions with no post-terminal samples."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.spatial.transform import Rotation
stem=Path(sys.argv[1])
r=json.loads(stem.with_suffix('.json').read_text())
with np.load(str(stem)+'_actor.npz') as z:
    x,ticks,layout=z['x'],z['ticks'],z['layout']
    assert int(z['seed'])==r['seed']
with np.load(str(stem)+'_trace.npz') as z:
    pose=z['pose']
    np.testing.assert_array_equal(z['layout'],layout)
    np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,r['steps']+1))
assert [s['condition'] for s in r['rows']]==['stock','dual_normal','normal_only','unsupported']
assert r['checkpoint_sha256']=='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
# The increments 601..605 follow, rather than precede, the action at tick 600.
motion=np.zeros((len(ticks),2,r['n']),np.float32)
live=np.empty_like(motion,dtype=bool)
for a,arm in enumerate([1,2]):
    row=r['rows'][arm]
    assert not any(row['invalid']) and row['palm_support'] and row['finger_lag_ms']==[0,80,60,40,20]
    assert row['cube_mu_at_palm']==(.8 if arm==1 else 0.)
    for j,lane in enumerate(layout[arm]):
        last=row['first_end_tick'][j]
        drop=row['first_drop_tick'][j]
        assert drop<0 or last==drop
        quat=Rotation.from_quat(np.vstack(([0,0,0,1],pose[:,lane,3:])))
        cs=np.r_[0.,np.cumsum(np.rad2deg((quat[1:]*quat[:-1].inv()).as_rotvec()[:,0]))]
        if last<0:
            np.testing.assert_allclose(cs[-1]/360,row['turns'][j],atol=.003)
        motion[:,a,j]=cs[ticks+5]-cs[ticks]
        live[:,a,j]=(last<0)|(ticks+5<last)
s=x.reshape(len(ticks),4,r['n'],37)[:,1:3]
assert np.isfinite(motion[live]).all()
np.savez_compressed(str(stem)+'_pairs.npz',inputs=s,motion=motion,live=live,ticks=ticks,seed=r['seed'])
print(stem,'eligible windows per condition',live.sum(axis=(0,2)).tolist(),flush=True)
