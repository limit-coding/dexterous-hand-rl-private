"""Evaluate frozen pre-action predictors on two independent seeds, clustered by starting pose."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

here=Path(__file__).resolve().parent
store=here.parent
kinds=['phase','encoder','fusion']
domains=['normal','zero']
seeds={'fit':592147,'A':817394,'B':261957}
regularization=.001

def dataset(lab):
    stem=store/('fusion_sense32_'+lab)
    r=json.loads(stem.with_suffix('.json').read_text())
    with np.load(str(stem)+'_pairs.npz') as z:
        x,y,live=z['inputs'],z['motion'],z['live']
        ticks=z['ticks']
        assert int(z['seed'])==r['seed']==seeds[lab]
    assert r['n']==64 and r['steps']==1500 and x.shape==(180,2,64,37)
    np.testing.assert_array_equal(ticks, np.arange(600,1500,5))
    with np.load(str(stem)+'_initial.npz') as z:
        for key in ('pose','joints'):
            np.testing.assert_array_equal(z[key],np.broadcast_to(z[key][0],z[key].shape))
    assert not any(row['invalid'][j] for row in r['rows'] for j in range(64))
    blocks=[]
    for d in range(2):
        which=live[:,d,:]
        # Keep every eligible complete window. Each start stays in its seed throughout.
        blocks.append((x[:,d][which].astype(float), (y[:,d][which]<-1).astype(float), np.nonzero(which)[1]))
    return blocks

def design(x,kind):
    angle=np.arctan2(x[:,31],x[:,32])
    phase=np.column_stack([f(a*angle) for a in range(1,5) for f in (np.sin,np.cos)])
    if kind=='phase': return phase
    hand=x[:,list(range(14))+list(range(19,26))]
    if kind=='fusion':
        touch=x[:,list(range(14,19))+list(range(26,31))]
        hand=np.column_stack((hand,touch))
    return np.column_stack((phase,hand,hand*phase[:,:1],hand*phase[:,1:2]))

def fit(x,y,kind):
    d=design(x,kind)
    mu,sd=d.mean(0),d.std(0).clip(.01)
    a=np.column_stack((np.ones(len(d)),((d-mu)/sd).clip(-8,8)))
    def loss(w):
        logits=a@w
        ridge=w.copy()
        ridge[0]=0
        return (np.logaddexp(0,logits).mean()-y@logits/len(y)+regularization*(ridge@ridge)/2,
                a.T@(expit(logits)-y)/len(y)+regularization*ridge)
    opt=minimize(loss,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':450,'ftol':1.e-11})
    assert opt.success,opt.message
    w=opt.x
    return dict(mu=mu,sd=sd,w=w,threshold=np.quantile(expit(a@w),.8))

def predict(x,kind,coeff):
    z=((design(x,kind)-coeff['mu'])/coeff['sd']).clip(-8,8)
    return expit(coeff['w'][0]+z@coeff['w'][1:])

def score(y,p,threshold):
    pos=y.sum()
    neg=len(y)-pos
    assert pos>0 and neg>0
    tp=float(y[p>=threshold].sum())
    flags=int((p>=threshold).sum())
    auc=(rankdata(p)[y.astype(bool)].sum()-pos*(pos+1)/2)/(neg*pos)
    return dict(n=len(y),reverse=int(pos),rate=y.mean(),brier=np.mean((p-y)**2),auc=auc,
                threshold=threshold,alerts=flags,hits=int(tp),precision=tp/max(1,flags),recall=tp/pos)

def frozen():
    train_file=store/'fusion_sense32_fit_pairs.npz'
    fitted=store/'拨动前回摆预测权重.npz'
    manifest=store/'拨动前回摆预测冻结记录.json'
    x,y,_=dataset('fit')[0]
    design_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    train_hash=hashlib.sha256(train_file.read_bytes()).hexdigest()
    if not manifest.exists():
        models={kind:fit(x,y,kind) for kind in kinds}
        temp=fitted.with_suffix('.tmp.npz')
        np.savez_compressed(temp,**{kind+'_'+k:v for kind in kinds for k,v in models[kind].items()})
        temp.replace(fitted)
        record=dict(train_hash=train_hash,design_hash=design_hash,fit_seed=seeds['fit'],
                    model_hash=hashlib.sha256(fitted.read_bytes()).hexdigest(),windows=len(y),reverse=int(y.sum()))
        tmp=manifest.with_suffix('.tmp')
        tmp.write_text(json.dumps(record,indent=2))
        tmp.replace(manifest)
    record=json.loads(manifest.read_text())
    assert record['train_hash']==train_hash and record['design_hash']==design_hash
    assert record['model_hash']==hashlib.sha256(fitted.read_bytes()).hexdigest()
    with np.load(fitted) as z:
        models={kind:{k:(float(z[kind+'_'+k]) if k=='threshold' else z[kind+'_'+k]) for k in ('mu','sd','w','threshold')} for kind in kinds}
    return models,record

def main():
    models,record=frozen()
    batches=[dataset(l) for l in 'AB']
    result=dict(seeds=seeds,domains={},train_normal_windows=record['windows'],train_normal_reverse=record['reverse'],
                l2=regularization,model_hash=record['model_hash'])
    rng=np.random.default_rng(167324)
    for domain,domain_name in enumerate(domains):
        data=[b[domain] for b in batches]
        rows={}
        metrics=[]
        outcomes=np.concatenate([values[1] for values in data])
        for kind,model in models.items():
            pred=[predict(test[0],kind,model) for test in data]
            rows[kind]=dict(pooled=score(outcomes,np.concatenate(pred),model['threshold']),
                            by_seed=[score(test[1],p,model['threshold']) for test,p in zip(data,pred)])
            metrics.append(pred)
        diff=[]
        counts=[]
        for (_,label,trial),enc,fusion in zip(data,*metrics[1:]):
            diff.append(np.bincount(trial,weights=(enc-label)**2-(fusion-label)**2,minlength=64))
            counts.append(np.bincount(trial,minlength=64))
        # Resample entire starting trajectories, preserving model pairing within each seed.
        num,den=0.,0.
        for d,n in zip(diff,counts):
            idx=rng.integers(64,size=(12000,64))
            num+=d[idx].sum(1)
            den+=n[idx].sum(1)
        ci=np.quantile(num/den,[.025,.975]).tolist()
        effect=float(np.sum(diff)/np.sum(counts))
        np.testing.assert_allclose(effect,rows['encoder']['pooled']['brier']-rows['fusion']['pooled']['brier'])
        result['domains'][domain_name]=dict(metrics=rows,encoder_minus_fusion_brier=effect,ci=ci,
            starts=128,starts_contributing=[int(np.count_nonzero(n)) for n in counts])
    out=store/'动作前反馈预测回摆两批.json'
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(out)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--freeze',action='store_true')
    if p.parse_args().freeze:
        print(frozen()[1])
    else:
        main()
