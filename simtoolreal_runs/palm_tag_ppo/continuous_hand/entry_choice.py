"""Fit and apply a selector of three frozen opening strokes, using the settled hand state."""
import json
from pathlib import Path

import numpy as np


def hand_features(frames):
    # The time dimension is second: 200 ms ago, 100 ms ago, current.
    last=frames[:,-1]
    enc=last[:,:7]
    tracking_error=(last[:,7:14]-enc)*.5
    motion=(enc-frames[:,0,:7])*.5
    touch=frames[:,:,-5:]
    return np.column_stack((enc,tracking_error,motion,touch.mean(1),touch[:,-1]-touch[:,0]))


def choose(model, frames):
    x=hand_features(frames)
    z=np.clip((x-model['mean'])/model['scale'],-5.,5.)
    predicted=z@np.asarray(model['coef']).T+model['intercept']
    best=predicted.argmax(1)
    fixed=model['best_fixed']
    gain=predicted[np.arange(len(best)),best]-predicted[:,fixed]
    return np.where(gain>=model['margin'],best,fixed)


def fit(path, out):
    report=json.loads(path.read_text())
    with np.load(path.with_name(path.stem+'_trace.npz')) as z:
        x=hand_features(z['decision_frames'])
        chosen=z['choices']
        live=z['decision_live']
    assert report['mode']=='fit' and len(set(chosen))==3
    mean=x[live].mean(0)
    scale=np.maximum(.005,x[live].std(0))
    z=np.clip((x-mean)/scale,-5.,5.)
    target=np.asarray(report['passed'],float)-np.asarray(report['drops'],float)
    coef,intercept,values=[],[],[]
    for arm in range(3):
        idx=live & (chosen==arm)
        a,y=z[idx],target[idx]
        centered=a-a.mean(0)
        regularizer=.10*idx.sum()*np.eye(a.shape[1])
        b=np.linalg.solve(centered.T@centered+regularizer,centered.T@(y-y.mean()))
        coef.append(b.tolist())
        intercept.append(float(y.mean()-a.mean(0)@b))
        values.append(float(target[chosen==arm].mean()))
    result=dict(source=path.name,train_seed=report['seed'],library=report['library'],
                mean=mean.tolist(),scale=scale.tolist(),coef=coef,intercept=intercept,margin=.03,
                best_fixed=int(np.argmax(values)),training_values=values)
    out.write_text(json.dumps(result,indent=2))
    print('best fixed arm',result['best_fixed'],'utilities',values,flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    fit(args.report,args.out)
