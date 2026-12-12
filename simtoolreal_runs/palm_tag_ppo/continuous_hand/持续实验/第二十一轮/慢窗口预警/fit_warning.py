"""Freeze a hand-feedback slowdown forecast and evaluate on whole held-out episodes."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

folder = Path(__file__).resolve().parents[1]
kinds = ['phase', 'encoder', 'fused']


def dataset(label):
    path = folder / ('fusion_slow21_' + label + '_examples.npz')
    with np.load(path) as z:
        data = {key: z[key] for key in z}
    assert np.array_equal(data['ticks'], np.arange(210, 2881, 10))
    assert data['current'].shape[:2] == data['valid'].shape == data['span_deg'].shape
    assert data['current'].shape[-1] == 37 and np.isfinite(data['current']).all()
    return data


def features(data, kind):
    current = data['current']
    phase = np.arctan2(current[...,31], current[...,32])
    h = np.stack([f(k*phase) for k in (1,2,3,4) for f in (np.sin,np.cos)], axis=-1)
    since = (data['ticks'] * .02 - 4.2)[:, None]
    clock = np.stack((np.exp(-since/2), np.exp(-since/8), since/60), axis=-1)
    h = np.concatenate((h, np.broadcast_to(clock, h.shape[:2]+(3,))), axis=-1)
    if kind == 'phase':
        return h
    # Both hand models see the same motor targets, encoder, previous action and phase.
    selected = [*range(14), *range(19,26), *range(34,37)]
    if kind == 'fused':
        selected += [*range(14,19), *range(26,31)]
    pieces = [data[name][...,selected] for name in ('current','mean','change')]
    return np.concatenate([h, *pieces, pieces[0]*h[...,0:1], pieces[0]*h[...,1:2]], axis=-1)


def risk(model, x):
    x = np.clip((x-model['mean'])/model['scale'], -5., 5.)
    return expit(x @ np.asarray(model['coef']) + model['intercept'])


def fit(x, y):
    mean, scale = x.mean(0), np.maximum(.02, x.std(0))
    x = np.ascontiguousarray(np.clip((x-mean)/scale, -5., 5.), dtype=float)
    y = np.asarray(y, dtype=float)

    def loss(w):
        z = x @ w[:-1] + w[-1]
        err = expit(z)-y
        return (np.logaddexp(0,z).sum()-y@z+5*w[:-1]@w[:-1],
                np.r_[x.T@err+10*w[:-1], err.sum()])

    initial = np.zeros(x.shape[1]+1)
    initial[-1] = np.log(y.mean()/(1-y.mean()))
    trained = minimize(loss, initial, jac=True, method='L-BFGS-B', options={'maxiter':600})
    assert trained.success, trained.message
    return dict(mean=mean.tolist(), scale=scale.tolist(), coef=trained.x[:-1].tolist(),
                intercept=float(trained.x[-1]))


def train(data):
    seed = int(data['seed'])
    assert seed == 695314
    n = data['valid'].shape[1]
    permutation = np.random.default_rng(731496).permutation(n)
    cal = np.zeros(n, bool)
    cal[permutation[:n//4]] = True
    train_mask = data['valid'] & ~cal
    held = data['valid'] & cal
    y = data['span_deg'] < 15
    assert y[train_mask].any() and y[held].any()
    models = {}
    for kind in kinds:
        x = features(data, kind)
        m = fit(x[train_mask], y[train_mask])
        m['threshold'] = float(np.quantile(risk(m,x[held & ~y]), .95))
        models[kind] = m
    return dict(seed=seed, sha256=str(data['sha256']), fit_trials=int((~cal).sum()),
                calibration_trials=int(cal.sum()), calibration_ids=np.flatnonzero(cal).tolist(),
                units='every 0.2s; predict next 2s window starting 0.4s later', models=models)


def evaluate(record, data):
    seed = int(data['seed'])
    assert seed != record['seed'] and record['sha256'] == str(data['sha256'])
    valid = data['valid']
    y = data['span_deg'] < 15
    positive = valid & y
    # Each uninterrupted sequence of positive targets contributes one onset.
    onset = positive & ~np.vstack((np.zeros_like(positive[:1]), positive[:-1]))
    output, losses = {}, {}
    for kind in kinds:
        model = record['models'][kind]
        p = risk(model, features(data, kind))
        flag = p >= model['threshold']
        truth, score = y[valid], p[valid]
        n1, n0 = int(truth.sum()), int((~truth).sum())
        rows = np.argsort(-score, kind='stable')
        sorted_truth = truth[rows]
        precision = np.cumsum(sorted_truth)/np.arange(1, len(rows)+1)
        # End-of-tie-group precision makes AP invariant to input episode order.
        end = np.r_[np.flatnonzero(np.diff(score[rows]) != 0), len(rows)-1]
        ap = (np.diff(np.r_[0,np.cumsum(sorted_truth)[end]])*precision[end]).sum()/n1
        err = (p-y)**2
        losses[kind] = (err*valid).sum(0)
        bands = {}
        for label, period in [('entry_to_rhythm', data['ticks']<500), ('later', data['ticks']>=500)]:
            group = valid & period[:, None]
            actual = positive & group
            bands[label] = dict(windows=int(group.sum()), positive=int(actual.sum()), detected=int((flag&actual).sum()),
                                false_alerts=int((flag&group&~y).sum()), onsets=int((onset&group).sum()),
                                onset_detected=int((flag&onset&group).sum()))
        output[kind] = dict(time_bands=bands, auc=float((rankdata(score)[truth].sum()-n1*(n1+1)/2)/(n1*n0)),
                            average_precision=float(ap), brier=float(err[valid].mean()),
                            detected=int((flag & positive).sum()), false_alerts=int((flag & valid & ~y).sum()),
                            onset_detected=int((flag & onset).sum()))
    rng = np.random.default_rng(seed+32)
    counts = valid.sum(0)
    sample = rng.integers(0, len(counts), (6000, len(counts)))
    differences = {}
    for k in ('phase','encoder'):
        gain = losses[k]-losses['fused']
        replica = gain[sample].sum(1)/counts[sample].sum(1)
        differences[k] = dict(mean=float(gain.sum()/counts.sum()), ci=np.quantile(replica,[.025,.975]).tolist())
    return dict(seed=seed, episodes=len(counts), windows=int(valid.sum()), positive=int(positive.sum()),
                skipped_due_to_termination=int((~valid).sum()), onsets=int(onset.sum()), models=output,
                paired_brier_gain_fused=differences)


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


if __name__ == '__main__':
    label = sys.argv[1]
    path = folder/'持续旋转预警模型.json'
    data = dataset(label)
    if label == 'fit':
        output = train(data)
        save(path, output)
    else:
        output = evaluate(json.loads(path.read_text()), data)
        output['frozen_model_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        save(folder/('持续旋转预警_'+label+'.json'), output)
