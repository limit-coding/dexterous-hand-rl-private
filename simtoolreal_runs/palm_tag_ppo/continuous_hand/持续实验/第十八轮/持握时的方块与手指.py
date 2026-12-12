"""Measure passive settling and available fingertip signals before the first stroke."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

p=Path(sys.argv[1])
with np.load(p) as z:
    pose=z['pose']
    force=z['feedback_N']
    q=z['joints']
    drop=z['drop']
    layout=z['layout']
    seed=int(z['seed'])
with np.load(p.with_name(p.name.replace('_startup','_initial'))) as z:
    initial=z['pose']
    np.testing.assert_array_equal(z['layout'],layout)
    center=(initial[0,:,:3]-z['jitter_m']).mean(axis=0)
escaped=(np.linalg.norm(pose[:,:,:,:3]-center,axis=3)>.11)|(pose[:,:,:,2]<.18)
first=lambda flags:np.where(flags.any(0),flags.argmax(0)+1,-1)
np.testing.assert_array_equal(first(escaped),first(drop))
def angle(a,b):
    shape=a.shape[:-1]
    ra=Rotation.from_quat(a.reshape(-1,4))
    rb=Rotation.from_quat(b.reshape(-1,4))
    return np.rad2deg((rb*ra.inv()).magnitude()).reshape(shape)
def distribution(v,mask):
    if not mask.any():
        return None
    return np.quantile(v[mask],[.1,.5,.9]).tolist()
rows=[]
for arm in (0,1):
    tick=first(drop)[arm]
    assert not ((tick>0)&(tick<=30)).any()
    p0=initial[arm]
    p1,p6=pose[4,arm],pose[29,arm]
    metrics=dict(release_to_hold_mm=1000*np.linalg.norm(p6[:,:3]-p0[:,:3],axis=1),
                 release_to_hold_deg=angle(p0[:,3:],p6[:,3:]),
                 last_half_second_mm=1000*np.linalg.norm(p6[:,:3]-p1[:,:3],axis=1),
                 last_half_second_deg=angle(p1[:,3:],p6[:,3:]),
                 largest_joint_change_deg=np.rad2deg(abs(q[29,arm]-q[4,arm]).max(1)),
                 mean_loaded_fingers=(force[15:30,arm]>.05).sum(-1).mean(0))
    sub=[]
    for label,mask in [('all',np.ones(len(tick),bool)),('drop_by_4p2',tick>0),('held_at_4p2',tick<0)]:
        sub.append(dict(label=label,n=int(mask.sum()),**{k:distribution(v,mask) for k,v in metrics.items()}))
    rows.append(dict(condition=['nominal','free_1'][arm],groups=sub))
dest=p.with_name(p.stem+'_settled.json')
dest.write_text(json.dumps(dict(seed=seed,quantiles=[.1,.5,.9],rows=rows),indent=2))
print(rows[1]['groups'][0])
