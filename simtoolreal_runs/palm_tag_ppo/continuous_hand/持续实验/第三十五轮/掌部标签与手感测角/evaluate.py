"""Compare full 2-s signed rotation estimates on matched pre-action windows, with and without the palm camera."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.spatial.transform import Rotation
import increments

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'第三十四轮/手感估计净转角'))
import estimate as linear
import nonlinear
models=['direct_hand','sum_hand','camera_plus_hand']
def fuse(fix,hand):
    # Frame 0 starts the window; hand[k] estimates the motion from frame k to k+1.
    assert fix.shape==(21,4) and hand.shape==(20,)
    seen=np.flatnonzero(np.isfinite(fix).all(1))
    amount=hand.sum()
    covered=0
    visual=0.
    for a,b in zip(seen[:-1],seen[1:]):
        if b-a>3:continue
        vis=np.rad2deg((Rotation.from_quat(fix[b])*Rotation.from_quat(fix[a]).inv()).as_rotvec()[0])
        amount+=vis-hand[a:b].sum()
        covered+=b-a
        visual+=vis
    return float(amount),int(covered),float(visual)

def measure(lab, measurements=here):
    head=here/('fusion_camearly35_'+lab)
    r=json.loads(head.with_suffix('.json').read_text())
    n=r['n']
    assert r['seed']==dict(A=963417,B=318764)[lab] and n==32 and r['camera_trace_hz']==10
    assert r['checkpoint_sha256']==linear.checkpoint and r['rows'][2]['condition']==linear.names[2]
    with np.load(str(head)+'_hand.npz') as z,np.load(str(head)+'_initial.npz') as ini,np.load(measurements/(lab+'_标签测量.npz')) as cam:
        assert str(cam['hand_sha'])==increments.sha(Path(str(head)+'_hand.npz'))
        assert str(cam['camera_sha'])==increments.sha(Path(str(head)+'_camera.npz'))
        np.testing.assert_array_equal(ini['layout'],z['layout'])
        ticks=z['ticks']
        x=z['x'][:,2*n:,:]
        q=np.concatenate([ini['pose'][2,None,:,3:],z['pose'][:,2*n:,3:]])
        end=z['end'][2*n:]
        measured,grid,alive=cam['measured'],cam['ticks'],cam['alive']
        np.testing.assert_array_equal(alive,(end<0)|(grid[:,None]<end[None,:]))
    np.testing.assert_array_equal(end,r['rows'][2]['first_drop_tick'])
    rot=Rotation.from_quat(q.reshape(-1,4))
    dx=np.rad2deg((rot[n:]*rot[:-n].inv()).as_rotvec()[:,0]).reshape(650,n)
    truth=np.vstack([np.zeros(n),dx.cumsum(0)])
    observed=np.isfinite(measured[:,:,0])
    assert not (observed&~alive).any()
    true_quat=q[grid][observed]
    angle_error=np.rad2deg((Rotation.from_quat(measured[:,:,3:][observed])*Rotation.from_quat(true_quat).inv()).magnitude())
    ii,jj=np.nonzero(alive)
    ix=np.searchsorted(ticks,grid[ii])
    np.testing.assert_array_equal(ticks[ix],grid[ii])
    hand=np.full(alive.shape,np.nan)
    hand[ii,jj]=increments.estimate(x,ix,jj,increments.freeze())
    take=grid[ii]>=210
    rows,lanes=ix[take],jj[take]
    net_model=nonlinear.fit()
    raw=linear.features(x,ticks,rows,lanes,'fusion')
    z=((raw-net_model['fusion_center'])/net_model['fusion_sd']).clip(-6,6)
    direct=nonlinear.expand(z,net_model['fusion_w'],net_model['fusion_phase'])@net_model['fusion_beta']
    results=[]
    for i,j,b in zip(ii[take],lanes,direct):
        f=measured[i-20:i+1,j,3:]
        inc=hand[i-19:i+1,j]
        assert np.isfinite(inc).all()
        value,covered,visual=fuse(f,inc)
        true=float(truth[grid[i],j]-truth[grid[i]-100,j])
        results.append(dict(trial=int(j),tick=int(grid[i]),truth=true,direct_hand=float(b),sum_hand=float(inc.sum()),
                            camera_plus_hand=value,covered=covered,visual=visual))
    return dict(rows=results,camera_frame_rotation_error_deg=angle_error.tolist(),frames=int(alive.sum()),fixes=int(observed.sum()),
                seed=r['seed'],n=n)

def pool(measurements=here):
    q=Rotation.from_euler('x',np.arange(21)[:,None]*2.,degrees=True).as_quat()
    np.testing.assert_allclose(fuse(q,np.ones(20)),[40.,20,40.],atol=1.e-8)
    q[4:9]=np.nan
    np.testing.assert_allclose(fuse(q,np.ones(20)),[34.,14,28.],atol=1.e-8)
    q[:]=np.nan
    np.testing.assert_allclose(fuse(q,np.ones(20)),[20.,0,0.],atol=1.e-8)
    batches=[measure(l,measurements) for l in 'AB']
    all_rows=[r for b in batches for r in b['rows']]
    eligible=[sorted({r['trial'] for r in b['rows']}) for b in batches]
    means={}
    for m in models:
        means[m]=[np.array([np.mean([abs(r[m]-r['truth']) for r in b['rows'] if r['trial']==i]) for i in ids]) for b,ids in zip(batches,eligible)]
    rng=np.random.default_rng(175692)
    effects={}
    for ref in models[:2]:
        delta=[a-b for a,b in zip(means[ref],means['camera_plus_hand'])]
        boots=sum(rng.choice(v,(12000,len(v))).sum(1) for v in delta)/sum(map(len,delta))
        effects[ref]=dict(gain_deg=float(np.concatenate(delta).mean()),ci_deg=np.quantile(boots,[.025,.975]).tolist(),by_seed_deg=[v.mean() for v in delta])
    summary=dict(primary='direct hand minus camera plus hand, equal weight per eligible trial',seeds=[b['seed'] for b in batches],
        starts=64,eligible_starts_by_seed=[len(ids) for ids in eligible],windows=len(all_rows),
        valid_fixes=sum(b['fixes'] for b in batches),alive_frames=sum(b['frames'] for b in batches),
        pose_error_median_p95_deg=np.quantile(np.concatenate([b['camera_frame_rotation_error_deg'] for b in batches]),[.5,.95]).tolist(),
        mae_deg={k:np.concatenate(v).mean() for k,v in means.items()},effects=effects,
        coverage_fraction=np.mean([r['covered']/20 for r in all_rows]),covered_all=sum(r['covered']==20 for r in all_rows),
        covered_none=sum(r['covered']==0 for r in all_rows),
        below15={m:dict(actual=sum(r['truth']<15 for r in all_rows),alarms=sum(r[m]<15 for r in all_rows),
                        hits=sum(r[m]<15 and r['truth']<15 for r in all_rows)) for m in models})
    for lab,b in zip('AB',batches):
        (measurements/('逐窗口_'+lab+'.json')).write_text(json.dumps(b,allow_nan=False))
    (measurements/'标签与手感测角两批.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(summary,flush=True)
if __name__=='__main__':pool()
