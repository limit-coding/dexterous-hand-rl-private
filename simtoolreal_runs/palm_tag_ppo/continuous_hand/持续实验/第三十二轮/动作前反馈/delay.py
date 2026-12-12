"""Paired sensor-age perturbation of the frozen readout on identical held-out trajectories."""
from pathlib import Path
import json,time
import numpy as np
from predict import frozen,predict,score,store
models,record=frozen()
pad_columns=list(range(14,19))+list(range(26,31))
remaining=np.setdiff1d(np.arange(37),pad_columns)
target=store/'回摆预测的触觉时延敏感性.json'

def run():
    output={}
    rng=np.random.default_rng(897214)
    for domain,name in enumerate(['normal','zero']):
        effects={lag:[] for lag in (1,2)}
        actual=[]; scores={lag:[] for lag in (0,1,2)}; counts=[]
        for lab in 'AB':
            with np.load(store/('fusion_sense32_'+lab+'_pairs.npz')) as z:
                buf=z['inputs'][:,domain].astype(float)
                mask=z['live'][:,domain]
                motion=z['motion'][:,domain]
            # Restrict all lag variants to identical valid decisions with a 200 ms history.
            take=mask[2:]&mask[1:-1]&mask[:-2]
            trials=np.nonzero(take)[1]
            cur=buf[2:][take]
            y=(motion[2:][take]<-1).astype(float)
            actual.append(y)
            pred=[]
            for lag in (0,1,2):
                x=cur.copy()
                past=buf[2-lag:len(buf)-lag][take]
                x[:,pad_columns]=past[:,pad_columns]
                np.testing.assert_array_equal(cur[:,remaining],x[:,remaining])
                if lag==0:np.testing.assert_array_equal(cur,x)
                p=predict(x,'fusion',models['fusion'])
                scores[lag].append(p)
                pred.append(p)
            counts.append(np.bincount(trials,minlength=64))
            for lag in (1,2):
                changes=(pred[lag]-y)**2-(pred[0]-y)**2
                effects[lag].append(np.bincount(trials,weights=changes,minlength=64))
        truth=np.concatenate(actual)
        details={}
        for lag in (0,1,2):
            p=np.concatenate(scores[lag])
            details[str(100*lag)]=score(truth,p,models['fusion']['threshold'])
            if lag:
                se,ct=0.,0.
                for val,n in zip(effects[lag],counts):
                    idx=rng.integers(64,size=(12000,64))
                    se+=val[idx].sum(1);ct+=n[idx].sum(1)
                err=float(np.sum(effects[lag])/np.sum(counts))
                details[str(100*lag)].update(brier_increase=err,ci=np.quantile(se/ct,[.025,.975]).tolist())
        output[name]=details
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(model=record['model_hash'],seeds=[817394,261957],domains=output),indent=2,allow_nan=False))
    tmp.replace(target)
if __name__=='__main__':
    while not (store/'动作前反馈预测回摆两批.json').exists():time.sleep(25)
    run()
