"""Frozen nonlinear encoder and fusion estimates, checked against the same linear estimator."""
import json
import numpy as np
from estimate import folder, features, data, source, sha, freeze, names, seeds
from pathlib import Path

weight_file = folder/'非线性权重.npz'
manifest = folder/'非线性冻结记录.json'

def expand(z,w,phase):
    return np.column_stack((np.ones(len(z)), z, np.sqrt(2.)*np.cos(z@w+phase)))

def fit():
    if not manifest.exists():
        x,t,idx,lanes,y,n=data('fit')
        weights=1/np.bincount(lanes)[lanes]
        weights/=weights.sum()
        params={}
        for name in ('encoder','fusion'):
            rng=np.random.default_rng(691253)
            raw=features(x,t,idx,lanes,name)
            center=np.average(raw,axis=0,weights=weights)
            sd=np.sqrt(np.average((raw-center)**2,axis=0,weights=weights)).clip(.01)
            z=((raw-center)/sd).clip(-6,6)
            w=rng.normal(size=(z.shape[1],384))/np.sqrt(z.shape[1])
            phase=rng.uniform(0,2*np.pi,384)
            a=expand(z,w,phase)
            reg=.02*np.eye(a.shape[1]);reg[0,0]=0.
            beta=np.linalg.solve((a.T*weights)@a+reg,(a.T*weights)@y)
            for k,v in [('center',center),('sd',sd),('w',w),('phase',phase),('beta',beta)]:
                params[name+'_'+k]=v
        tmp=weight_file.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**params)
        tmp.replace(weight_file)
        manifest.write_text(json.dumps(dict(model=sha(weight_file),script=sha(Path(__file__)),
            train=sha(Path(str(source('fit'))+'_hand.npz')),n=n,seed=seeds['fit'],
            primary='thumb high, late delivered hand history, linear fusion MAE minus nonlinear fusion MAE on independent C/D'),indent=2))
    m=json.loads(manifest.read_text())
    assert m['model']==sha(weight_file) and m['script']==sha(Path(__file__))
    return dict(np.load(weight_file))

def test(labels):
    lin=freeze()
    model=fit()
    batches=[]
    for lab in labels:
        x,t,idx,lanes,y,n=data(lab)
        preds={}
        for k in ('encoder','fusion'):
            raw=features(x,t,idx,lanes,k)
            z=((raw-model[k+'_center'])/model[k+'_sd']).clip(-6,6)
            preds[k]=expand(z,model[k+'_w'],model[k+'_phase'])@model[k+'_beta']
            if k=='fusion':
                old=((raw-lin[k+'_mean'])/lin[k+'_sd']).clip(-6,6)
                preds['linear_fusion']=lin[k+'_beta'][0]+old@lin[k+'_beta'][1:]
        batches.append((lanes,y,n,preds))
    rng=np.random.default_rng(762846)
    report={}
    for j,name in enumerate(names):
        vals={k:[] for k in ('linear_fusion','fusion','encoder')}
        low={k:np.zeros(3,dtype=int) for k in vals}
        for lanes,y,n,preds in batches:
            use=lanes//n==j
            ids=lanes[use]%n
            counts=np.bincount(ids,minlength=n)
            truth=y[use]
            for k,p in preds.items():
                pred=p[use]
                mae=np.bincount(ids,weights=abs(pred-truth),minlength=n)
                vals[k].append(mae[counts>0]/counts[counts>0])
                low[k]+=[(truth<15).sum(),(pred<15).sum(),((truth<15)&(pred<15)).sum()]
        effects={}
        for k in ('linear_fusion','encoder'):
            diff=[a-b for a,b in zip(vals[k],vals['fusion'])]
            boots=sum(rng.choice(v,(12000,len(v))).sum(1) for v in diff)/sum(map(len,diff))
            effects[k]=dict(gain_deg=np.concatenate(diff).mean(),ci_deg=np.quantile(boots,[.025,.975]).tolist(),by_seed=[v.mean() for v in diff])
        report[name]=dict(mae_deg={k:np.concatenate(v).mean() for k,v in vals.items()},gains=effects,
            eligible_by_seed=[len(a) for a in vals['fusion']],threshold_counts_true_alert_hit={k:v.tolist() for k,v in low.items()})
    (folder/('非线性角度复验_'+labels+'.json')).write_text(json.dumps(dict(model=sha(weight_file),seeds=[seeds[l] for l in labels],materials=report),indent=2,allow_nan=False))
    print(report[names[2]])
if __name__=='__main__':
    import sys
    if sys.argv[1]=='freeze':fit()
    else:test(sys.argv[1])
