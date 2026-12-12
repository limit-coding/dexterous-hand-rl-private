"""Detect retained, persistent stalls from two seconds of hand history; hold out entire trials."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def hand_features(history):
    """Twenty time-ordered, 10 Hz samples, with time preceding the batch axis."""
    assert history.shape[0] == 20 and history.shape[-1] == 26
    enc = history[:, :, :7]
    error = (history[:, :, 7:14] - enc) * .5
    touch = history[:, :, -5:]
    return np.column_stack((enc.mean(0), enc.std(0), error.mean(0), error.std(0),
                            np.abs(np.diff(enc, axis=0)).mean(0),
                            touch.mean(0), touch.std(0), np.abs(np.diff(touch, axis=0)).mean(0)))


def dataset(path):
    with np.load(path) as z:
        hand=z['hand']
        delta=z['delta']
        end=z['first_end']
        passed=z['passed']
        seed=int(z['seed'])
        np.testing.assert_array_equal(z['ticks'],np.arange(0,3000,5))
    cumulative=np.vstack((np.zeros(len(end)),np.cumsum(np.rad2deg(delta.astype(float)),axis=0)))
    ticks=np.arange(250,2901,10)
    valid=(end[None,:]<0)|(end[None,:]>ticks[:,None]+100)
    y=((cumulative[ticks]-cumulative[ticks-100])<15.) & ((cumulative[ticks+100]-cumulative[ticks])<15.) & valid
    # Decisions every 200 ms. Each feature uses only t-1.9 s through t.
    chunks=[]
    for tick in ticks:
        h=hand[tick//5-19:tick//5+1]
        chunks.append(hand_features(h))
    qualified10=((cumulative[100:501]-cumulative[:401]).min(0)>=15.) & ((end<0)|(end>500))
    return dict(seed=seed,x=np.asarray(chunks),y=y,valid=valid,ticks=ticks,passed=passed,qualified10=qualified10)


def train(data,fit_ids):
    x=data['x'][:,fit_ids]
    v=data['valid'][:,fit_ids]
    y=data['y'][:,fit_ids][v]
    raw=x[v].astype(float)
    mean=raw.mean(0)
    scale=np.maximum(.005,raw.std(0))
    norm=np.clip((raw-mean)/scale,-5.,5.)
    # Equal total weight per viable trial rather than per surviving time sample.
    weights=np.broadcast_to(1/np.maximum(1,v.sum(0)),v.shape)[v].copy()
    weights/=weights.sum()
    def loss(b):
        z=norm@b[:-1]+b[-1]
        e=(expit(z)-y)*weights
        return (np.dot(weights,np.logaddexp(0,z)-y*z)+.015*np.dot(b[:-1],b[:-1]),
                np.r_[norm.T@e+.03*b[:-1],e.sum()])
    result=minimize(loss,np.zeros(norm.shape[1]+1),method='L-BFGS-B',jac=True)
    assert result.success,result.message
    return dict(mean=mean.tolist(),scale=scale.tolist(),coef=result.x[:-1].tolist(),bias=result.x[-1])


def sustained(data,model,ids):
    x=data['x'][:,ids]
    z=np.clip((x-model['mean'])/model['scale'],-5.,5.)
    p=expit(z@model['coef']+model['bias'])
    p[2:]=np.minimum.reduce([p[:-2],p[1:-1],p[2:]])
    p[:2]=0.
    return p


def performance(data,model,ids):
    y=data['y'][:,ids]
    valid=data['valid'][:,ids]
    alarm=(sustained(data,model,ids)>model['threshold']) & valid
    target=y.any(0)
    accurate=(alarm&y).any(0)
    clean=data['passed'][ids]
    assert not y[:,clean].any()
    late=data['qualified10'][ids] & ~y[data['ticks']<=500].any(0) & y[data['ticks']>500].any(0)
    delays=[]
    for j in np.flatnonzero(accurate):
        delays.append((np.flatnonzero(alarm[:,j]&y[:,j])[0]-np.flatnonzero(y[:,j])[0])*.2)
    return dict(n=len(ids),stall_trials=int(target.sum()),detected=int(accurate.sum()),
                clean_full_successes=int(clean.sum()),clean_with_false_alert=int(alarm[:,clean].any(0).sum()),
                late_stalls_after_good_first10=int(late.sum()),late_detected=int((late&accurate).sum()),
                stalled_trials_with_prior_false_alert=int(sum(alarm[:np.flatnonzero(y[:,j])[0],j].any() for j in np.flatnonzero(target))),
                median_delay_from_label_s=float(np.median(delays)) if delays else None)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ('training','test','out'):
        parser.add_argument(arg,type=Path)
    opts=parser.parse_args()
    src=dataset(opts.training)
    check=dataset(opts.test)
    assert src['seed']!=check['seed']
    ids=np.random.default_rng(397105).permutation(len(src['passed']))
    fit,cal=np.split(ids,[round(len(ids)*.7)])
    model=train(src,fit)
    clean=cal[src['passed'][cal]]
    peaks=sustained(src,model,clean).max(0)
    model['threshold']=float(np.sort(peaks)[int(np.ceil(.95*len(peaks)))-1])
    summary=dict(train_seed=src['seed'],test_seed=check['seed'],fit_n=len(fit),cal_n=len(cal),model=model,
                 calibration=performance(src,model,cal),test=performance(check,model,np.arange(len(check['passed']))))
    opts.out.write_text(json.dumps(summary,indent=2))
    print(summary['calibration'],summary['test'])
