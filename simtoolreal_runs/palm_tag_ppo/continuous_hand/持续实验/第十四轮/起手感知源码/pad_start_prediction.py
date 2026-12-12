"""Test whether fused early hand readings encode inward translation and impending drops."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from grasp_height_estimate import fit, predict


def dataset(path,tick):
    report=json.loads(path.read_text())
    assert report['split'] and report['steps']==210
    assert len(report['rows'])==1 and report['rows'][0]['condition']=='cycle_1_pad_quantized'
    with np.load(path.with_name(path.stem+'_hand.npz')) as z:
        times=z['ticks']
        index,=np.flatnonzero(times==tick)
        history=z['obs'][index-2:index+1].transpose(1,0,2).astype(float)
        # Only information available on the hand at (or before) the prediction instant.
        enc=history[:,:,:7]
        err=(history[:,:,7:14]-enc)*.5
        touch=history[:,:,-5:]
        assert history.shape==(report['n'],3,26) and int(z['seed'])==report['seed']
        x=np.concatenate((enc,err,touch),axis=2).reshape(len(history),-1)
        y=(z['xyz'][0,:,1]-z['xyz'][index,:,1])*1000
        alive=z['alive'][index]
        drop=np.asarray(report['rows'][0]['drops'],bool)
    return x[alive],y[alive,None],drop[alive]


def logistic(x,labels):
    mean=x.mean(0)
    scale=np.maximum(.005,x.std(0))
    a=np.clip((x-mean)/scale,-5,5)
    def loss(weights):
        scores=a@weights[1:]+weights[0]
        penalty=.05
        err=expit(scores)-labels
        objective=np.mean(np.logaddexp(0,scores)-labels*scores)+penalty*np.sum(weights[1:]**2)/2
        return objective,np.r_[err.mean(),a.T@err/len(labels)+penalty*weights[1:]]
    res=minimize(loss,np.zeros(a.shape[1]+1),jac=True,method='L-BFGS-B')
    assert res.success,res.message
    return dict(mean=mean.tolist(),scale=scale.tolist(),w=res.x.tolist())


def probability(x,model):
    a=np.clip((x-model['mean'])/model['scale'],-5,5)
    w=np.asarray(model['w'])
    return expit(a@w[1:]+w[0])


def run(paths):
    seeds=[json.loads(p.read_text())['seed'] for p in paths]
    assert seeds==[459218,817635,629473]
    checks=[]
    for tick in (60,80):
        train=dataset(paths[0],tick)
        x,y,d=train
        assert d.any() and not d.all()
        reg=fit(x,y,.1)
        risk=logistic(x,d)
        # Frozen threshold budgets alerts on 10% of retained training episodes.
        threshold=float(np.quantile(probability(x,risk)[~d],.90))
        median=float(np.median(y))
        metric=[]
        for seed,p in zip(seeds[1:],paths[1:]):
            tx,ty,td=dataset(p,tick)
            pr=probability(tx,risk)
            flagged=pr>=threshold
            ranked=rankdata(pr)
            pos=int(td.sum())
            neg=len(td)-pos
            auc=(ranked[td].sum()-pos*(pos+1)/2)/(pos*neg) if pos and neg else None
            metric.append(dict(seed=seed,n=len(td),drops=pos,displacement_mae_mm=float(abs(predict(tx,reg)-ty).mean()),
                               constant_mae_mm=float(abs(ty-median).mean()),auc=auc,
                               true_alerts=int((flagged&td).sum()),false_alerts=int((flagged&~td).sum())))
        checks.append(dict(tick=tick,train_n=len(d),threshold=threshold,regression=reg,risk=risk,tests=metric))
    return dict(seeds=seeds,checks=checks)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('reports',type=Path,nargs=3)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.reports),indent=2,allow_nan=False))
