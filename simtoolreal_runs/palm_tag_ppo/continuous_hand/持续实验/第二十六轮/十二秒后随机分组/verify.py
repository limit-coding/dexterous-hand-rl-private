"""Independently rebuild landmark strata and late motion from archived 50 Hz poses."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def verify(p):
    r=json.loads(p.read_text())
    alloc=r['allocation']
    arm,block,st=[np.asarray(alloc[k]) for k in ('arm','block','stratum')]
    assert r['n']==576 and r['steps']==3000 and r['labels']==['original','fast','local']
    assert r['max_clock_step_error']<1.e-5 and r['landmark_tick']==600
    row=r['rows'][0]
    assert row['condition']=='randomized_hand' and not any(row['invalid'])
    assert r['checkpoint_sha256']=='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
    assert row['pad_mu']==.5 and row['finger_lag_ms']==[0,80,60,40,20]
    with np.load(p.with_name(p.stem+'_trace.npz')) as z:
        pose,ids=z['pose'],z['layout'][0]
        np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,3001))
    ticks=np.asarray(row['first_drop_tick'])
    np.testing.assert_array_equal(np.asarray(alloc['pre_ended']),(ticks>0)&(ticks<=600))
    for num in np.unique(block[block>=0]):
        group=block==num
        np.testing.assert_array_equal(np.sort(arm[group]),np.arange(3))
        assert len(np.unique(st[group]))==1
    assert (block<0).sum()<=6
    # Recover RNG assignment independently from the recorded, pre-treatment covariates.
    rng=np.random.default_rng(np.random.SeedSequence([r['seed'],4287]))
    net=np.asarray(alloc['pre_net_deg'])
    tail=np.asarray(alloc['pre_last2_deg'])
    for key in np.unique(st):
        idx=np.where(st==key)[0]
        order=np.lexsort((rng.random(len(idx)),net[idx]/360+tail[idx]/120))
        for t in range(0,len(idx),3):
            lanes=idx[order[t:t+3]]
            np.testing.assert_array_equal(arm[lanes],rng.permutation(3)[:len(lanes)])
    late=[]
    for i,lane in enumerate(ids):
        q=Rotation.from_quat(np.vstack(([0.,0.,0.,1.],pose[:,lane,3:])))
        dx=np.rad2deg((q[1:]*q[:-1].inv()).as_rotvec()[:,0])
        cum=np.r_[0.,dx.cumsum()]
        win=cum[100:]-cum[:-100]
        if st[i]!=0:
            np.testing.assert_allclose([cum[600],win[500],win[:501].min()],
                [net[i],tail[i],alloc['pre_min2_deg'][i]],atol=.08)
            assert (st[i]==2)==(win[:501].min()>=15.)
        survived=ticks[i]<0
        qualified=survived and cum[-1]-cum[600]>=4.8*360 and win[600:].min()>=15 and cum[-1]-cum[-501]>=360
        late.append(bool(qualified))
        if survived:
            np.testing.assert_allclose([cum[-1]/360,win.min()], [row['turns'][i],row['min2'][i]],atol=.012)
            assert bool(row['passed'][i])==(cum[-1]>=2160 and win.min()>=15 and cum[-1]-cum[-501]>=360)
    dest=p.with_name(p.stem+'_verified.json')
    tmp=dest.with_suffix('.partial')
    tmp.write_text(json.dumps(dict(seed=r['seed'],late_qualified=late,groups=np.bincount(arm).tolist())))
    tmp.replace(dest)
if __name__=='__main__':
    verify(Path(sys.argv[1]))
