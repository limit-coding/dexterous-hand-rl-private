"""Fit on physically verified 4.2-second rollouts; validate with direct policy inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

folder=Path(__file__).resolve().parents[1]
root=folder.parents[1]
previous=folder.parent/'第十八轮'
sys.path.insert(0,str(root))
from paired_bus_clock import clocks
TICKS=(30,40,50,60)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def encoder_from_joints(q):
    assets=root.parents[2]/'simtoolreal/assets/gmh15'
    table=np.array(json.loads((assets/'control.json').read_text())['finger_path_degrees'],np.float32)
    points=np.deg2rad(table[:,1:])
    origin=points[:-1]
    line=np.diff(points,axis=0)
    d=q[...,3:].reshape(*q.shape[:-1],4,1,3)-origin
    u=np.clip((d*line).sum(-1)/np.maximum((line**2).sum(-1),1e-9),0,1)
    i=((d-u[...,None]*line)**2).sum(-1).argmin(-1)
    v=np.take_along_axis(u,i[...,None],axis=-1)[...,0]
    flex=table[i,0]+v*(table[i+1,0]-table[i,0])
    urdf=ET.parse(assets/'gmh15.urdf')
    upper=[float(urdf.find(f"joint[@name='right_thumb_joint_{j}']/limit").get('upper')) for j in range(3)]
    return np.clip(np.concatenate((flex,q[...,:3]/np.array(upper,np.float32)),axis=-1),0,1)

def observations(base):
    with np.load(base.with_name(base.name+'_startup.npz')) as z:
        # Snapshots are post-physics; held touch belongs to the action that led to that step.
        joints,target,force,drop=[z[k] for k in ('joints','target','feedback_N','drop')]
        seed=int(z['seed'])
    with np.load(base.with_name(base.name+'_initial.npz')) as z:
        initial=z['joints']
        assert int(z['seed'])==seed
        np.testing.assert_array_equal(z['offset_xyz_mm'],[[0,0,0],[-.6,6.6,5.1]])
    phase=np.random.default_rng(np.random.SeedSequence([seed,296])).random(drop.shape[2])
    trace=json.loads((folder.parent/'第十二轮/sdk_clock_heldout12.json').read_text())
    reads,_=clocks(trace,phase,210)
    times=np.array(TICKS)[:,None]+np.array([-10,-5,0])
    q=np.concatenate((initial[None],joints[:max(TICKS)]),axis=0)
    latest=np.take(q,1,axis=1)[:,np.arange(len(phase))]
    encoder=encoder_from_joints(latest)
    gathered=encoder[reads[times],np.arange(len(phase))]
    goals=target[times-1,1]
    h=np.concatenate((gathered,goals-gathered,np.log1p(force[times,1])),axis=-1)
    first=np.where(drop[:,1].any(0),drop[:,1].argmax(0)+1,-1)
    return h.transpose(0,2,1,3),first,seed

def from_actor(base):
    with np.load(base.with_name(base.name+'_decisions.npz')) as z:
        np.testing.assert_array_equal(z['ticks'],TICKS)
        h=z['history'][:,1][:,:,[0,1,3],:]
    enc=(h[:,:,:,:7]+1)*.5
    err=(h[:,:,:,7:14]-h[:,:,:,:7])*.5
    return np.concatenate((enc,err,h[:,:,:,-5:]),axis=-1)

def features(h,kind):
    if kind=='encoder':
        h=h[:,:,:14]
    # Smooth and change over the last 0.2 s. Inputs are all available at the decision.
    return np.concatenate((h.mean(1),h[:,-1]-h[:,0]),axis=1)
def fit(x,y):
    mean=x.mean(0); scale=np.maximum(x.std(0),.02)
    a=np.clip((x-mean)/scale,-5,5)
    a=np.column_stack((np.ones(len(a)),a))
    def objective(w):
        logits=a@w
        reg=w.copy(); reg[0]=0
        return float(np.logaddexp(0,logits).sum()-y@logits+5*np.dot(reg,reg)),a.T@(expit(logits)-y)+10*reg
    opt=minimize(objective,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B')
    assert opt.success
    model=dict(mean=mean.tolist(),scale=scale.tolist(),weights=opt.x.tolist())
    model['threshold']=float(np.quantile(predict(model,x)[~y],.9))
    return model
def predict(m,x):
    a=np.clip((x-m['mean'])/m['scale'],-5,5)
    w=np.asarray(m['weights'])
    return expit(w[0]+a@w[1:])
def score(y,p,flag,tick,first):
    n1=int(y.sum()); n0=int((~y).sum())
    auc=float((rankdata(p)[y].sum()-n1*(n1+1)/2)/(n1*n0)) if n1 and n0 else None
    lead=(first[y&flag]-tick)*.02
    return dict(n=len(y),early_drops=n1,true_alerts=int((flag&y).sum()),false_alerts=int((flag&~y).sum()),
                auc=auc,brier=float(np.mean((p-y)**2)),median_lead_s=float(np.median(lead)) if len(lead) else None)
def run(base,mode):
    h,first,seed=observations(base)
    record=folder/'无穿入起点预警模型.json'
    if mode=='validate':
        online=from_actor(base)
        np.testing.assert_allclose(h,online,atol=4e-5,rtol=0)
        h=online
        model=json.loads(record.read_text())
        assert seed!=model['seed']
    else:
        assert seed==294671
        model=dict(seed=seed,fit_source_sha256=sha(base.with_name(base.name+'_startup.npz')),primary_tick=50,models={})
    results={}
    perm=np.random.default_rng(984631).permutation(h.shape[1])
    folds=np.empty(len(perm),int);folds[perm]=np.arange(len(perm))%5
    for j,tick in enumerate(TICKS):
        eligible=(first>tick)|(first<0)
        y=first[eligible]>0
        scores={}
        for kind in ('encoder','combined'):
            key=f'{tick}_{kind}'
            x=features(h[j,eligible],kind)
            if mode=='fit':
                model['models'][key]=fit(x,y)
                p=np.empty(len(y));flag=np.zeros(len(y),bool)
                for f in range(5):
                    test=folds[eligible]==f
                    m=fit(x[~test],y[~test])
                    p[test]=predict(m,x[test]);flag[test]=p[test]>=m['threshold']
            else:
                m=model['models'][key]
                p=predict(m,x);flag=p>=m['threshold']
            scores[kind]=score(y,p,flag,tick,first[eligible])
        results[str(tick)]=scores
    if mode=='fit':
        if record.exists():
            assert json.loads(record.read_text())==model
        else:
            record.write_text(json.dumps(model,indent=2,allow_nan=False))
    summary=dict(seed=seed,mode=mode,model_sha256=sha(record),rows=results)
    dest=folder/(f'预警评估_{seed}.json')
    dest.write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(results[str(model['primary_tick'])])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('--mode',required=True,choices=['fit','validate'])
    a=p.parse_args()
    run(a.base,a.mode)
