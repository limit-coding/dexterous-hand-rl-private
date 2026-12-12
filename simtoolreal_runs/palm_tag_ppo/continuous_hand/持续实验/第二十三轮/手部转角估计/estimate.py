"""Learn a causal 2 s turn estimate from the recorded command, encoder and tactile history."""
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.linalg import solve

KINDS = ('phase','encoder','fused')
MODES = {'nominal':('fusion_slow21',695314), 'materials':('fusion_observer23',835217)}
TESTS = {'nominal':(381645,942761), 'materials':(467392,751863)}


def read(path):
    with np.load(path) as z:
        data={k:z[k] for k in z.files}
    assert str(data['sha256']) == '44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
    return data


def features(d,kind):
    take,x=d['take'],d['x']
    angle=np.arctan2(x[take,:,31],x[take,:,32])
    time=(d['ticks'][take]*.02)[:,None]*np.ones_like(angle)
    cols=[u[...,None] for k in (1,2,3,4) for u in (np.sin(k*angle),np.cos(k*angle))]
    cols += [np.exp(-time[...,None]/s) for s in (2,8)]
    if kind!='phase':
        # Encoder, previous command, encoder changes and previous policy action.
        ids=list(range(14))+list(range(19,26))+list(range(34,37))
        if kind=='fused':
            ids+=list(range(14,19))+list(range(26,31))
        history=x[:,:,ids]
        for offset in (15,10,5,0):
            # Five actor invocations, 100 ms apart, in each trailing half-second bin.
            batch=np.stack([history[take-offset-i] for i in range(5)])
            cols.extend((batch.mean(0),batch.std(0)))
    return np.concatenate(cols,axis=-1).astype('f4')


def per_trial_subset(valid,lanes):
    ti,li=[],[]
    for lane in np.flatnonzero(lanes):
        times=np.flatnonzero(valid[:,lane])
        if len(times):
            chosen=times[np.linspace(0,len(times)-1,min(32,len(times)),dtype=int)]
            ti.extend(chosen)
            li.extend([lane]*len(chosen))
    return np.asarray(ti),np.asarray(li)


def nonlinear(x,model):
    z=np.clip((x-model['mean'])/model['scale'],-5,5)
    return np.concatenate([np.ones((len(z),1)),z,np.tanh(z@model['projection']+model['bias'])],axis=1)


def fit(folder,domain,*,source=None,kinds=KINDS,load_data=read,feature_builder=features):
    prefix,seed=MODES[domain] if source is None else source
    data=load_data(folder/f'{prefix}_fit_past2.npz')
    assert int(data['seed'])==seed
    n=int(data['n'])
    cal=np.zeros(n,bool)
    cal[np.random.default_rng(392754).permutation(n)[:n//4]]=True
    lanes=np.tile(cal,len(data['names']))
    it,il=per_trial_subset(data['valid'],~lanes)
    ct,cl=per_trial_subset(data['valid'],lanes)
    description={'training_seed':seed,'calibration_start_ids':np.flatnonzero(cal).tolist(),
                 'train_examples':len(it),'calibration_examples':len(ct),'predicts':'past 2 s world +X degrees',
                 'regularization':{},'sha256':str(data['sha256'])}
    weights={}
    for kind in kinds:
        array=feature_builder(data,kind)
        x=array[it,il]
        model={'mean':x.mean(0),'scale':np.maximum(.005,x.std(0))}
        rng=np.random.default_rng(549632)
        model['projection']=rng.normal(0,1/np.sqrt(x.shape[1]),(x.shape[1],128)).astype('f4')
        model['bias']=rng.uniform(-1,1,128).astype('f4')
        train=nonlinear(x,model)
        hold=nonlinear(array[ct,cl],model)
        y=data['target'][it,il]
        cross=train.T@train
        rhs=train.T@y
        options=[]
        for regularization in (.3,3.,30.,300.):
            diagonal=np.full(cross.shape[0],regularization)
            diagonal[0]=1.e-8
            coef=solve(cross+np.diag(diagonal),rhs,assume_a='pos')
            error=float(np.abs(hold@coef-data['target'][ct,cl]).mean())
            options.append((error,regularization,coef))
        best,lam,model['coef']=min(options,key=lambda v:v[0])
        description['regularization'][kind]=dict(weight=lam,calibration_mae_deg=best)
        weights.update({kind+'_'+k:v for k,v in model.items()})
    dest=folder/f'{domain}_转角估计权重.npz'
    tmp=dest.with_suffix('.partial')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream,**weights)
    tmp.replace(dest)
    description['weights_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    write(folder/f'{domain}_估计模型.json',description)


def write(path,data):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)


def evaluate(folder,train_domain,test_domain,label,*,kinds=KINDS,load_data=read,feature_builder=features,
             compare_to='fused',baselines=('phase','encoder')):
    prefix=MODES[test_domain][0]
    data=load_data(folder/f'{prefix}_{label}_past2.npz')
    record=json.loads((folder/f'{train_domain}_估计模型.json').read_text())
    weights=folder/f'{train_domain}_转角估计权重.npz'
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==record['weights_sha256']
    seed=int(data['seed'])
    assert seed==TESTS[test_domain]['AB'.index(label)] and seed!=record['training_seed']
    assert str(data['sha256'])==record['sha256']
    valid,y=data['valid'],data['target']
    n=int(data['n'])
    rows={str(k):{} for k in data['names']}
    losses={}
    with np.load(weights) as z:
        for kind in kinds:
            model={k[len(kind)+1:]:z[k] for k in z.files if k.startswith(kind+'_')}
            x=feature_builder(data,kind)
            xv=x.reshape(-1,x.shape[-1])
            pred=np.concatenate([nonlinear(v,model)@model['coef'] for v in np.array_split(xv,16)]).reshape(y.shape)
            for j,name in enumerate(rows):
                arm=slice(j*n,(j+1)*n)
                keep=valid[:,arm]
                delta=pred[:,arm]-y[:,arm]
                error=np.abs(delta)
                counts=keep.sum(0)
                participants=counts>0
                per_lane=(error*keep).sum(0)/np.maximum(1,counts)
                losses[kind,name]=per_lane[participants]
                slow=(y[:,arm]<15)&keep
                flagged=(pred[:,arm]<15)&keep
                rows[name][kind]=dict(trials=n,measurable_trials=int(participants.sum()),valid_windows=int(keep.sum()),
                                      trial_mean_mae_deg=float(per_lane[participants].mean()),
                                      median_absolute_error_deg=float(np.median(error[keep])),
                                      bias_deg=float(delta[keep].mean()),slow_windows=int(slow.sum()),
                                      detected=int((slow&flagged).sum()),false_alerts=int((flagged&~slow).sum()),
                                      per_trial_mae=np.where(participants,per_lane,-1.).tolist())
    for name in rows:
        rng=np.random.default_rng(695238)
        intervals={}
        for kind in baselines:
            gain=losses[kind,name]-losses[compare_to,name]
            draws=rng.choice(gain,(8000,len(gain))).mean(1)
            intervals[kind]=dict(mean=float(gain.mean()),ci=np.quantile(draws,[.025,.975]).tolist())
        rows[name]['paired_mae_gain_deg']=intervals
    write(folder/f'{train_domain}_{test_domain}_{label}_转角误差.json',
          dict(seed=seed,train_seed=record['training_seed'],sha256=record['weights_sha256'],conditions=rows))
