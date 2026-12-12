"""Audit drift over synthetic 2, 4, 6 and 10 s intervals with a known start angle."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder/'手部转角估计'))
from estimate import MODES,TESTS,features,nonlinear,read,write

DURATIONS=(2,4,6,10)


def audit(domain,label):
    record=json.loads((folder/f'{domain}_估计模型.json').read_text())
    weights=folder/f'{domain}_转角估计权重.npz'
    assert record['weights_sha256']==hashlib.sha256(weights.read_bytes()).hexdigest()
    data=read(folder/(MODES[domain][0]+'_'+label+'_past2.npz'))
    seed=int(data['seed'])
    assert seed==TESTS[domain]['AB'.index(label)] and seed!=record['training_seed']
    ticks=data['ticks'][data['take']]
    points=np.arange(130,int(ticks[-1])+1,100)
    positions=np.searchsorted(ticks,points)
    np.testing.assert_array_equal(ticks[positions],points)
    angle=data['target'][positions]
    valid=data['valid'][positions]
    # Once a trial ends, all later updates must remain censored even if the hand resets.
    assert not (valid[1:]&~valid[:-1]).any()
    n=int(data['n'])
    actual=np.vstack((np.zeros(angle.shape[1]),angle.cumsum(0,dtype=np.float64)))
    results={str(name):{} for name in data['names']}
    with np.load(weights) as z:
        for kind in ('phase','encoder','fused'):
            model={k[len(kind)+1:]:z[k] for k in z.files if k.startswith(kind+'_')}
            observed=features(data,kind)[positions]
            flat=observed.reshape(-1,observed.shape[-1])
            predicted=(nonlinear(flat,model)@model['coef']).reshape(angle.shape)
            predicted=np.vstack((np.zeros(angle.shape[1]),predicted.cumsum(0)))
            for seconds in DURATIONS:
                length=seconds//2
                delta=(predicted[length:]-predicted[:-length])-(actual[length:]-actual[:-length])
                for j,name in enumerate(results):
                    ids=slice(j*n,(j+1)*n)
                    ok=valid[length-1:,ids]
                    d=delta[:,ids]
                    count=ok.sum(0)
                    keep=count>0
                    den=np.maximum(count,1)
                    mae=(abs(d)*ok).sum(0)/den
                    within=((abs(d)<=10)&ok).sum(0)/den
                    entry=dict(complete_intervals=int(ok.sum()),observed_trials=int(keep.sum()),total_trials=n,
                               mae_deg_by_trial=np.where(keep,mae,-1.).tolist(),
                               within10_by_trial=np.where(keep,within,-1.).tolist(),
                               equal_trial_mae_deg=float(mae[keep].mean()),
                               equal_trial_within10=float(within[keep].mean()),
                               signed_bias_deg=float(d[ok].mean()))
                    results[name].setdefault(kind,{})[str(seconds)]=entry
    return dict(seed=seed,model=record['weights_sha256'],conditions=results)


def summary(domain):
    batches=[json.loads((folder/f'{domain}_{label}_累计转角.json').read_text()) for label in 'AB']
    assert [r['seed'] for r in batches]==list(TESTS[domain])
    rows={}
    for arm in batches[0]['conditions']:
        by_length={}
        for seconds in DURATIONS:
            row={}
            maes={}
            for kind in ('phase','encoder','fused'):
                scores=[b['conditions'][arm][kind][str(seconds)] for b in batches]
                maes[kind]=[np.asarray(s['mae_deg_by_trial']) for s in scores]
                joined=np.concatenate(maes[kind])
                within=np.concatenate([s['within10_by_trial'] for s in scores])
                live=joined>=0
                np.testing.assert_array_equal(live,within>=0)
                row[kind]=dict(observed_trials=int(live.sum()),total_trials=sum(s['total_trials'] for s in scores),
                               complete_intervals=sum(s['complete_intervals'] for s in scores),
                               equal_trial_mae_deg=float(joined[live].mean()),equal_trial_within10=float(within[live].mean()))
            diffs=[(a-b)[(a>=0)&(b>=0)] for a,b in zip(maes['encoder'],maes['fused'])]
            rng=np.random.default_rng(432619)
            draws=sum(rng.choice(d,(10000,len(d))).sum(1) for d in diffs)/sum(map(len,diffs))
            row['touch_mae_gain_deg']=dict(estimate=float(np.concatenate(diffs).mean()),ci=np.quantile(draws,[.025,.975]).tolist())
            by_length[str(seconds)]=row
        rows[arm]=by_length
    write(folder/f'{domain}_累计转角两批.json',dict(seeds=TESTS[domain],conditions=rows))


while True:
    for domain,(prefix,_) in MODES.items():
        if not (folder/f'{domain}_估计模型.json').exists():
            continue
        for label in 'AB':
            dst=folder/f'{domain}_{label}_累计转角.json'
            if not dst.exists() and (folder/f'{prefix}_{label}_past2.npz').exists():
                write(dst,audit(domain,label))
        if all((folder/f'{domain}_{label}_累计转角.json').exists() for label in 'AB') and not (folder/f'{domain}_累计转角两批.json').exists():
            summary(domain)
    if all((folder/f'{domain}_累计转角两批.json').exists() for domain in MODES):
        break
    time.sleep(40)
