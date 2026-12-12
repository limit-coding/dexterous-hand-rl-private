"""Predict the first clearance failure within 400 ms using only already-delivered feedback."""
from pathlib import Path
import hashlib
import json
import sys

import mujoco as mj
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[2]))
from palm_mesh_review import fixed_geometry

NAMES=['uniform','thumb_low_ring_high','thumb_high_ring_low']
KINDS=['clock','encoder','fused']
SEEDS={'smoke':415627,'fit':639281,'A':381492,'B':761438}
from hand_features import predictors
SHA='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'

def write(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False))
    temp.replace(path)

def load(label):
    stem=folder.parent/f'fusion_sense29_{label}'
    r=json.loads(stem.with_suffix('.json').read_text())
    assert r['seed']==SEEDS[label] and r['steps']==650 and r['checkpoint_sha256']==SHA
    n=r['n']
    assert r['readback_envs']==[n]*3 and r['observed_decisions']==124
    with np.load(stem.with_name(stem.name+'_hand.npz')) as z:
        assert int(z['seed'])==SEEDS[label] and list(z['names'])==NAMES
        x,poses,ticks,end=z['x'],z['pose'],z['ticks'],z['end']
        np.testing.assert_array_equal(np.sort(z['layout'].ravel()),np.arange(3*n))
    assert x.shape==(124,3*n,37) and poses.shape==(650,3*n,7) and np.isfinite(x).all()
    np.testing.assert_array_equal(ticks,np.arange(30,650,5))
    for i,(row,mu) in enumerate(zip(r['rows'],[[.5,.5],[.35,.65],[.65,.35]],strict=True)):
        assert row['condition']==NAMES[i] and row['pad_mu_by_finger']==[mu[0],.5,.5,mu[1],.5]
        assert row['finger_lag_ms']==[0,80,60,40,20] and row['rate_factor']==1.
        np.testing.assert_array_equal(row['first_drop_tick'],end[i*n:(i+1)*n])
    model,data,geoms,cube,address=fixed_geometry()
    near=np.full(3*n,651)
    for i in range(3*n):
        last=end[i] if end[i]>0 else 500
        for t,p in enumerate(poses[:min(500,last),i],1):
            data.qpos[address:address+7]=p[[0,1,2,6,3,4,5]]
            mj.mj_kinematics(model,data)
            if any(mj.mj_geomDistance(model,data,g,cube,.25,None)<=.001 for g in geoms):
                near[i]=t
                break
    loss=np.minimum(near,np.where(end>0,end,651))
    mask=(ticks[:,None]>=210)&(ticks[:,None]<=480)&(ticks[:,None]<loss[None,:])
    ti,li=np.nonzero(mask)
    t=ticks[ti]
    target=loss[li]<=t+20
    return dict(X=predictors(x,ticks,ti,li),y=target,li=li,t=t,n=n,loss=loss,near=near,drop=end,seed=r['seed'])

def weights(lanes):
    w=1/np.bincount(lanes)[lanes]
    return w/w.mean()

def fit(d):
    hold=np.random.default_rng(583271).permutation(d['n'])[:d['n']//4]
    li,y=d['li'],d['y'].astype(float)
    cal=np.isin(li%d['n'],hold)
    train=~cal
    w=weights(li[train])
    wc=weights(li[cal])
    frozen={}
    for name,raw in d['X'].items():
        mu=np.average(raw[train],axis=0,weights=w)
        scale=np.sqrt(np.average((raw[train]-mu)**2,axis=0,weights=w)).clip(.01)
        v=np.clip((raw-mu)/scale,-5,5)
        x,yt=v[train],y[train]
        best=None
        for reg in [3.,30.,300.]:
            def cost(b):
                z=x@b[1:]+b[0]
                e=w*(expit(z)-yt)
                return w@(np.logaddexp(0,z)-yt*z)+reg/2*(b[1:]@b[1:]),np.r_[e.sum(),x.T@e+reg*b[1:]]
            opt=minimize(cost,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B',options={'maxiter':1000})
            assert opt.success,opt.message
            pred=expit(v[cal]@opt.x[1:]+opt.x[0])
            brier=np.average((pred-y[cal])**2,weights=wc)
            if best is None or brier<best[0]:
                best=(float(brier),reg,pred,opt.x)
        score,reg,pred,b=best
        neg=y[cal]==0
        order=np.argsort(pred[neg])
        cumulative=np.cumsum(wc[neg][order])
        thr=pred[neg][order][np.searchsorted(cumulative,.9*cumulative[-1])]
        frozen[name]=dict(mean=mu.tolist(),scale=scale.tolist(),coef=b.tolist(),cut=float(thr),reg=reg,cal_brier=score)
    return dict(fit_seed=d['seed'],held_placement_ids=hold.tolist(),models=frozen,
                observation_ticks=[210,480],lead_ticks=20,decision_ticks=5,reference_sha256=SHA)

def test(model,d):
    n,li,t,loss,y=d['n'],d['li'],d['t'],d['loss'],d['y']
    out={}
    for k,x in d['X'].items():
        m=model['models'][k]
        z=np.clip((x-m['mean'])/m['scale'],-5,5)
        p=expit(z@np.array(m['coef'][1:])+m['coef'][0])
        alarm=p>=m['cut']
        rows=[]
        for i in range(3*n):
            idx=li==i
            if not idx.any():
                rows.append(None)
                continue
            event=bool(y[idx].any())
            correct=t[idx&alarm&y]
            rows.append(dict(brier=float(np.mean((y[idx]-p[idx])**2)),decisions=int(idx.sum()),
                    true_decisions=int(y[idx].sum()),alerts=int(alarm[idx].sum()),false_alerts=int(alarm[idx&~y].sum()),
                    event=event,detected=bool(len(correct)),lead_ms=int(20*(loss[i]-correct.min())) if len(correct) else None,
                    near_first=bool(event and d['near'][i]==loss[i]),
                    drop_first=bool(event and d['drop'][i]==loss[i])))
        out[k]=rows
    return dict(seed=d['seed'],n=n,rows=out)

def pool(batches):
    rng=np.random.default_rng(491728)
    out={}
    for j,name in enumerate(NAMES):
        scores={}
        lanes={}
        for k in KINDS:
            parts=[[a for a in b['rows'][k][j*b['n']:(j+1)*b['n']] if a is not None] for b in batches]
            lanes[k]=[np.array([a['brier'] for a in rows]) for rows in parts]
            rows=sum(parts,[])
            counts={m:sum(a[m] for a in rows) for m in ['decisions','true_decisions','alerts','false_alerts','event','detected','near_first','drop_first']}
            lead=[a['lead_ms'] for a in rows if a['detected']]
            scores[k]=dict(eligible=len(rows),brier=float(np.concatenate(lanes[k]).mean()),
                median_warning_ms=float(np.median(lead)) if lead else None,**counts)
        contrasts=[]
        for a,b in [('clock','fused'),('encoder','fused')]:
            diff=[x-y for x,y in zip(lanes[a],lanes[b],strict=True)]
            draw=sum(rng.choice(x,(12000,len(x))).sum(1) for x in diff)/sum(map(len,diff))
            contrasts.append(dict(reference=a,added='fused',gain=float(np.concatenate(diff).mean()),ci=np.quantile(draw,[.025,.975]).tolist()))
        out[name]=dict(scores=scores,gains=contrasts)
    return dict(seeds=[b['seed'] for b in batches],rows=out)
