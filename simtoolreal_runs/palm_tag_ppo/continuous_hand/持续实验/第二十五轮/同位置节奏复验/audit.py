"""Check identical placement and pre-intervention trajectories and paired post-intervention survival."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation

def audit(root,lab):
    base=root/('fusion_rate23_'+lab)
    cross=root/('fusion_ratecross25_'+lab)
    r,s=[json.loads(p.with_suffix('.json').read_text()) for p in (base,cross)]
    assert (r['seed'],r['n'],r['steps'],r['checkpoint_sha256'])==(s['seed'],96,3000,s['checkpoint_sha256'])
    np.testing.assert_array_equal(r['phase'],s['phase'])
    with np.load(str(base)+'_initial.npz') as a,np.load(str(cross)+'_initial.npz') as b:
        for k in ('layout','pose','joints','jitter_m','offset_xyz_mm'):
            np.testing.assert_array_equal(a[k],b[k])
        layout=a['layout']
    with np.load(str(base)+'_trace.npz') as a,np.load(str(cross)+'_trace.npz') as b:
        np.testing.assert_array_equal(a['layout'],layout)
        np.testing.assert_array_equal(b['layout'],layout)
        np.testing.assert_array_equal(a['pose_ticks'],np.arange(1,3001))
        np.testing.assert_array_equal(b['pose_ticks'],np.arange(1,3001))
        pa,pb=a['pose'][:600],b['pose'][:600]
    rows=[]
    for i,(left,right,ids) in enumerate(zip(r['rows'],s['rows'],layout)):
        assert left['pad_mu']==right['pad_mu']
        assert left['rate_factor']==(1.,.9,1.1)[i%3] and right['rate_factor']==(1.1,.9,1.)[i%3]
        a,b=pa[:,ids],pb[:,ids]
        shift=np.linalg.norm(a[:,:,:3]-b[:,:,:3],axis=2).max(0)*1000
        qa=Rotation.from_quat(a[:,:,3:].reshape(-1,4))
        qb=Rotation.from_quat(b[:,:,3:].reshape(-1,4))
        turn=np.rad2deg((qa*qb.inv()).magnitude()).reshape(600,-1).max(0)
        identical=(a==b).all(axis=(0,2))
        pre_live=(np.asarray(left['first_drop_tick'])==-1)|(np.asarray(left['first_drop_tick'])>600)
        pre_live &= (np.asarray(right['first_drop_tick'])==-1)|(np.asarray(right['first_drop_tick'])>600)
        rows.append(dict(mu=left['pad_mu'],original_rate=left['rate_factor'],swapped_rate=right['rate_factor'],
                    minutely_pass_original=left['passed'],minutely_pass_swapped=right['passed'],
                    drop_original=left['drops'],drop_swapped=right['drops'],both_held_at_12=pre_live.tolist(),
                    identical_first12=identical.tolist(),max_separation_mm=shift.tolist(),max_orientation_deg=turn.tolist()))
    dest=Path(str(cross)+'_audit.json')
    tmp=dest.with_suffix('.partial')
    tmp.write_text(json.dumps(dict(seed=r['seed'],rows=rows),allow_nan=False))
    tmp.replace(dest)
if __name__=='__main__':
    audit(Path('run'),sys.argv[1])
