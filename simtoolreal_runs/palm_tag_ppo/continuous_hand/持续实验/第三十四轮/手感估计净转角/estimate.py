"""Estimate rotation over the previous two seconds, using only past hand feedback and control timing."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation

folder=Path(__file__).resolve().parent
archive=folder.parents[1]/'第二十九轮'
checkpoint='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
names=['uniform','thumb_low_ring_high','thumb_high_ring_low']
kinds=['clock','encoder','fusion']
seeds={'fit':639281,'A':381492,'B':761438,'C':824639,'D':573961}
penalty=.02

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def source(label):
    return (archive/('fusion_sense29_'+label) if label in ('fit','A','B') else
            folder/('fusion_earlyangle34_'+label))

def features(x,ticks,rows,lanes,kind):
    phase=np.arctan2(x[rows,lanes,31],x[rows,lanes,32])
    s=ticks[rows]/50.
    clock=[s,s*s,np.maximum(0,s-6),np.maximum(0,s-8),np.sin(phase),np.cos(phase),np.sin(2*phase),np.cos(2*phase)]
    if kind=='clock':return np.column_stack(clock)
    cols=list(range(14))+list(range(19,26))+list(range(34,37))
    if kind=='fusion':cols+=list(range(14,19))+list(range(26,31))
    history=x[:,:,cols]
    values=[np.column_stack(clock),history[rows,lanes]]
    # Four non-overlapping 500 ms blocks. Last observed action/phase are accessible to the hand.
    for j in range(4):
        t=rows[:,None] - j*5 - np.arange(5)
        h=history[t,lanes[:,None]]
        values += [h.mean(1), h.std(1)]
    return np.column_stack(values)

def data(label):
    p=source(label)
    r=json.loads(p.with_suffix('.json').read_text())
    n=r['n']
    assert r['seed']==seeds[label] and r['steps']==650 and r['checkpoint_sha256']==checkpoint
    with np.load(str(p)+'_hand.npz') as z,np.load(str(p)+'_initial.npz') as init:
        assert int(z['seed'])==int(init['seed'])==r['seed'] and list(z['names'])==names
        np.testing.assert_array_equal(z['layout'],init['layout'])
        x,ticks,end=z['x'],z['ticks'],z['end']
        q=np.concatenate([init['pose'][:,:,3:].reshape(1,3*n,4),z['pose'][:,:,3:]],axis=0)
    np.testing.assert_array_equal(ticks,np.arange(30,650,5))
    assert x.shape==(len(ticks),3*n,37)
    rot=Rotation.from_quat(q.reshape(-1,4))
    inc=np.rad2deg((rot[3*n:]*rot[:-3*n].inv()).as_rotvec()[:,0]).reshape(650,3*n)
    cum=np.concatenate([np.zeros((1,3*n)),inc.cumsum(0)])
    for i,row in enumerate(r['rows']):
        assert row['condition']==names[i] and row['finger_lag_ms']==[0,80,60,40,20]
        np.testing.assert_array_equal(row['first_drop_tick'],end[n*i:n*(i+1)])
    rows,lanes=np.nonzero((ticks[:,None]>=210)&(ticks[:,None]<=500)&((end<0)|(ticks[:,None]<end[None,:])))
    assert rows.min()>=19
    target=cum[ticks[rows],lanes]-cum[ticks[rows]-100,lanes]
    return x,ticks,rows,lanes,target,n

def freeze():
    fit=folder/'角度估计权重.npz'
    meta=folder/'冻结记录.json'
    if not meta.exists():
        x,ticks,rows,lanes,y,n=data('fit')
        weights=1./np.bincount(lanes)[lanes]
        weights/=weights.sum()
        params={}
        for k in kinds:
            raw=features(x,ticks,rows,lanes,k)
            mean=np.average(raw,axis=0,weights=weights)
            sd=np.average((raw-mean)**2,axis=0,weights=weights)**.5
            sd=sd.clip(.01)
            z=np.column_stack([np.ones(len(raw)),((raw-mean)/sd).clip(-6,6)])
            reg=np.diag([0.]+[penalty]*(z.shape[1]-1))
            beta=np.linalg.solve((z.T*weights)@z+reg,(z.T*weights)@y)
            for name,v in [('mean',mean),('sd',sd),('beta',beta)]:params[k+'_'+name]=v
        tmp=fit.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**params)
        tmp.replace(fit)
        info=dict(seed=seeds['fit'],windows=len(y),loss='per-episode-weighted squared error',ridge=penalty,
                  train_sha=sha(Path(str(source('fit'))+'_hand.npz')),script_sha=sha(Path(__file__)),weights_sha=sha(fit))
        meta.write_text(json.dumps(info,indent=2))
    info=json.loads(meta.read_text())
    assert info['script_sha']==sha(Path(__file__)) and info['weights_sha']==sha(fit) and info['train_sha']==sha(Path(str(source('fit'))+'_hand.npz'))
    return dict(np.load(fit))

def evaluate(labels):
    params=freeze()
    rng=np.random.default_rng(162459)
    batches=[]
    for label in labels:
        x,ticks,rows,lanes,y,n=data(label)
        pred={}
        for kind in kinds:
            raw=features(x,ticks,rows,lanes,kind)
            z=((raw-params[kind+'_mean'])/params[kind+'_sd']).clip(-6,6)
            b=params[kind+'_beta']
            pred[kind]=b[0]+z@b[1:]
        batches.append((lanes,y,n,pred))
    result={}
    for j,name in enumerate(names):
        by={k:[] for k in kinds}
        totals={k:np.zeros(4,dtype=int) for k in kinds}
        window_count=0
        for lanes,y,n,pred in batches:
            take=(lanes//n)==j
            ids=lanes[take]%n
            actual=y[take]
            counts=np.bincount(ids,minlength=n)
            window_count+=len(ids)
            for k,p in pred.items():
                est=p[take]
                error=np.bincount(ids,weights=np.abs(est-actual),minlength=n)
                by[k].append(error[counts>0]/counts[counts>0])
                low=actual<15
                alert=est<15
                totals[k]+=np.array([low.sum(),alert.sum(),(low&alert).sum(),len(low)])
        gain=[a-b for a,b in zip(by['encoder'],by['fusion'])]
        boots=sum(rng.choice(v,(12000,len(v))).sum(1) for v in gain)/sum(map(len,gain))
        result[name]=dict(windows=int(window_count),starts=sum(map(len,gain)),
            mean_absolute_error_deg={k:float(np.concatenate(v).mean()) for k,v in by.items()},
            by_seed_mean_absolute_error_deg={k:[float(a.mean()) for a in v] for k,v in by.items()},
            encoder_minus_fusion_deg=float(np.concatenate(gain).mean()),ci_deg=np.quantile(boots,[.025,.975]).tolist(),
            threshold_counts_true_flagged_hit_total={k:v.tolist() for k,v in totals.items()})
    out=dict(labels=labels,seeds=[seeds[v] for v in labels],primary='mean per-start absolute error in thumb-high material',materials=result)
    (folder/('净转角估计_'+labels+'.json')).write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps(result[names[2]]))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['freeze','AB','CD'])
    a=p.parse_args()
    if a.action=='freeze':freeze()
    else:evaluate(a.action)
