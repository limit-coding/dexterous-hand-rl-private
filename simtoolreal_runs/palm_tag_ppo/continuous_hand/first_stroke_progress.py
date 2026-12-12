"""Predict low two-second progress before the first handoff using deployable sensors."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata

from fit_handoff_risk import features, fit


def probabilities(model, x):
    normalized = np.clip((x - model['mean']) / model['scale'], -5., 5.)
    return expit(normalized @ model['weight'] + model['bias'])


def dataset(path, fall_model):
    with np.load(path) as data:
        ticks = data['sample_ticks']
        use = np.flatnonzero(np.isin(ticks,[70,75,80]))
        np.testing.assert_array_equal(ticks[use],[70,75,80])
        signal = features(data['hand'][use])['fusion']
        d, bad, pose = data['drop_tick'], data['invalid_tick'], data['poses']
        seed = int(data['seed'])
    live = ((d < 0) | (d > 80)) & ((bad < 0) | (bad > 80))
    fall_warning = probabilities(fall_model, signal) >= fall_model['threshold']
    n = len(d)
    quats = np.concatenate((np.tile([0.,0.,0.,1.],(1,n,1)), pose[:,:,3:]))
    rot = Rotation.from_quat(quats.reshape(-1,4))
    dx = (rot[n:]*rot[:-n].inv()).as_rotvec().reshape(len(pose), n, 3)[:,:,0]
    cum = np.concatenate((np.zeros((1,n)), np.cumsum(np.rad2deg(dx),axis=0)))
    windows = cum[100:]-cum[:-100]
    # All scored window endpoints are after the decision. Exclude falls from the positive class.
    slow = (windows.min(0)<15.) & (d<0) & (bad<0)
    keep = live & ~fall_warning
    return signal[keep], slow[keep], d[keep], seed


def evaluate(x, y, drops, model):
    prob = probabilities(model,x)
    alarm = prob >= model['threshold']
    hit = int((alarm & y).sum())
    npos, nneg = int(y.sum()), int((~y).sum())
    auc = (rankdata(prob)[y].sum()-npos*(npos+1)/2)/(npos*nneg)
    return dict(eligible=len(y),slow=npos,alarms=int(alarm.sum()),true=hit,
                slow_unwarned=int((~alarm & y).sum()),falls_warned=int((alarm & (drops>=0)).sum()),
                falls_unwarned=int((~alarm & (drops>=0)).sum()),auc=auc)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for arg in ('drop_warning','training','test','out'):
        p.add_argument(arg,type=Path)
    args = p.parse_args()
    fall_model = json.loads(args.drop_warning.read_text())['models']['fusion']['model']
    x, y, d, seed = dataset(args.training,fall_model)
    u, v, e, test_seed = dataset(args.test,fall_model)
    assert seed != test_seed
    model = fit(x,y)
    result = dict(tick=80, train_seed=seed,test_seed=test_seed,model=model,
                  train=evaluate(x,y,d,model),test=evaluate(u,v,e,model))
    args.out.write_text(json.dumps(result,indent=2))
    print(result['train'],result['test'])
