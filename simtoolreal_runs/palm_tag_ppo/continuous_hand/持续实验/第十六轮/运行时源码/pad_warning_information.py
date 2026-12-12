"""Estimate incremental predictive value of five pad inputs on the same held-out hands."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from pad_start_prediction import dataset,fit,predict,logistic,probability


def auc_parts(y,scores):
    pos=scores[y]
    neg=scores[~y]
    pair=(pos[:,None]>neg[None,:]).astype(float)+.5*(pos[:,None]==neg[None,:])
    auc=pair.mean()
    assert abs(auc-(rankdata(scores)[y].mean()-(len(pos)+1)/2)/len(neg))<1.e-8
    return float(auc),pair


def compare(paths):
    seeds=[json.loads(p.read_text())['seed'] for p in paths]
    assert seeds==[459218,817635,629473]
    result=[]
    rng=np.random.default_rng(278349)
    for tick in (60,80):
        x,y,d=dataset(paths[0],tick)
        tests=[dataset(p,tick) for p in paths[1:]]
        controls={}
        for variant in ('encoder','fusion'):
            def select(v):
                return v.reshape(len(v),3,19)[:,:,:14].reshape(len(v),42) if variant=='encoder' else v
            train=select(x)
            reg=fit(train,y,.1)
            risk=logistic(train,d)
            thr=float(np.quantile(probability(train,risk)[~d],.90))
            rows=[]
            for obs,target,drop in tests:
                pred=probability(select(obs),risk)
                alert=pred>=thr
                auc,pairs=auc_parts(drop,pred)
                err=abs(predict(select(obs),reg)-target).flatten()
                rows.append(dict(auc=auc,pairs=pairs,err=err,alert=alert,drop=drop))
            controls[variant]=rows
        summary=[]
        aucdiff=[]
        errdiff=[]
        for j,seed in enumerate(seeds[1:]):
            a,b=[controls[name][j] for name in ('encoder','fusion')]
            summary.append(dict(seed=seed,**{name:dict(auc=z['auc'],true_alerts=int((z['alert']&z['drop']).sum()),
                false_alerts=int((z['alert']&~z['drop']).sum()),drops=int(z['drop'].sum()),n=len(z['err']),
                mae_mm=float(z['err'].mean())) for name,z in [('encoder',a),('fusion',b)]}))
            # Pair bootstrap by episode, stratifying positives/negatives within each seed.
            dif=b['pairs']-a['pairs']
            p,n=dif.shape
            blocks=[]
            for _ in range(24):
                wp=rng.multinomial(p,np.full(p,1/p),size=250)
                wn=rng.multinomial(n,np.full(n,1/n),size=250)
                blocks.extend(((wp@dif)*wn).sum(1)/(p*n))
            aucdiff.append(blocks)
            diff=b['err']-a['err']
            errdiff.append(rng.choice(diff,(6000,len(diff))).mean(1))
        result.append(dict(tick=tick,tests=summary,delta_auc=float(np.mean([b['auc']-a['auc'] for a,b in zip(controls['encoder'],controls['fusion'])])),
                           delta_auc_ci=np.quantile(np.mean(aucdiff,axis=0),[.025,.975]).tolist(),
                           delta_mae_mm=float(np.mean([b['err'].mean()-a['err'].mean() for a,b in zip(controls['encoder'],controls['fusion'])])),
                           delta_mae_ci=np.quantile(np.mean(errdiff,axis=0),[.025,.975]).tolist()))
    return dict(seeds=seeds,checks=result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('paths',type=Path,nargs=3)
    a=p.parse_args()
    report=compare(a.paths)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)
