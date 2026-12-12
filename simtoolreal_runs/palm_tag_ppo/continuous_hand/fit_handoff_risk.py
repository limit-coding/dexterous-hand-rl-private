"""Fit a pre-handoff fall warning from hand sensors; evaluate the frozen warning on a fresh seed."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata


def features(hand):
    # Three 10 Hz observations, ending at the decision tick. Mirrorable on the control device.
    latest=hand[-1]
    error=(latest[:,7:14]-latest[:,:7])*.5
    encoder=np.concatenate((latest[:,:7], error, (latest[:,:7]-hand[0,:,:7])*.5),axis=1)
    logforce=hand[:,:,-5:]
    tactile=np.concatenate((logforce.mean(0),logforce[-1]-logforce[0]),axis=1)
    return dict(encoder=encoder,tactile=tactile,fusion=np.column_stack((encoder,tactile)))


def dataset(path):
    with np.load(path) as z:
        take=np.isin(z['sample_ticks'],[70,75,80])
        signal=z['hand'][take]
        drop=z['drop_tick']
        invalid=z['invalid_tick']
        keep=((drop<0)|(drop>80)) & (invalid<0)
        x=features(signal[:,keep])
        drop=drop[keep]
        contacts=(np.expm1(signal[-1,keep,-5:])>.1).sum(1)
        return x,(drop>=95)&(drop<=130),drop,contacts,int(z['seed'])


def fit(x,y):
    mean=x.mean(0)
    scale=np.maximum(x.std(0),.01)
    z=np.clip((x-mean)/scale,-5.,5.).astype(float)
    lam=.05
    def loss(b):
        logit=z@b[:-1]+b[-1]
        err=expit(logit)-y
        return (np.mean(np.logaddexp(0,logit)-y*logit)+.5*lam*np.dot(b[:-1],b[:-1]),
                np.r_[z.T@err/len(y)+lam*b[:-1],err.mean()])
    sol=minimize(loss,np.zeros(z.shape[1]+1),jac=True,method='L-BFGS-B')
    assert sol.success,sol.message
    b=sol.x
    cutoff=float(np.quantile(expit(z@b[:-1]+b[-1]),.8))
    return dict(mean=mean.tolist(),scale=scale.tolist(),weight=b[:-1].tolist(),bias=b[-1],threshold=cutoff)


def stats(model,x,y,drop,contacts):
    norm=np.clip((x-np.asarray(model['mean']))/np.asarray(model['scale']),-5.,5.)
    pred=expit(norm@np.asarray(model['weight'])+model['bias'])
    alarm=pred>=model['threshold']
    pos=int(y.sum());neg=int((~y).sum())
    auc=(rankdata(pred)[y].sum()-pos*(pos+1)/2)/(pos*neg)
    hit=alarm&y
    return dict(n=len(y),events=pos,alerts=int(alarm.sum()),true=int(hit.sum()),missed=int((~alarm&y).sum()),
                false_alerts=int((alarm&~y).sum()),false_still_held_at_4s=int((alarm&(drop<0)).sum()),
                median_lead_s=float(np.median((drop[hit]-80)*.02)) if hit.any() else None,auc=float(auc),
                true_with_two_loaded_tips=int((hit&(contacts>=2)).sum()),early_drops_under_300ms=int(((drop>80)&(drop<95)).sum()))


def main(train,test,out):
    a,y,d,c,seed_a=dataset(train)
    b,v,e,k,seed_b=dataset(test)
    assert seed_a!=seed_b and set(a)==set(b)
    models={}
    for name in a:
        model=fit(a[name],y)
        models[name]=dict(model=model,train=stats(model,a[name],y,d,c),test=stats(model,b[name],v,e,k))
    out.write_text(json.dumps(dict(train_seed=seed_a,test_seed=seed_b,tick=80,models=models),indent=2))
    print({name:item['test'] for name,item in models.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for field in ('train','test','out'):
        p.add_argument(field,type=Path)
    args=p.parse_args()
    main(args.train,args.test,args.out)
