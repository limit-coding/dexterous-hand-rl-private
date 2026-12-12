"""Estimate placement height and settled height from the first six hand samples."""
import argparse
import json
from pathlib import Path

import numpy as np


def dataset(path):
    with np.load(path) as z:
        h = z['hand'][1:7].transpose(1, 0, 2).astype(float)
        end = z['first_end']
        good = (end < 0) | (end > 30)
        labels = np.column_stack((z['offsets'][:, 2], z['pose'][29, :, 2])) * 1000.
        seed = int(z['seed'])
    enc = h[:, :, :7]
    error = (h[:, :, 7:14] - enc) * .5
    touch = h[:, :, -5:]
    parts = {name: np.concatenate(channels, axis=2).reshape(len(h), -1)[good]
             for name, channels in [('encoder', [enc, error]), ('fusion', [enc, error, touch])]}
    return seed, labels[good], parts


def fit(x, y, regularization):
    mean = x.mean(0)
    scale = np.maximum(.005, x.std(0))
    a = np.clip((x - mean) / scale, -5., 5.)
    center = a.mean(0)
    a -= center
    bias = y.mean(0)
    w = np.linalg.solve(a.T @ a + len(x) * regularization * np.eye(x.shape[1]), a.T @ (y - bias))
    return dict(mean=mean.tolist(), scale=scale.tolist(), center=center.tolist(), w=w.tolist(), bias=bias.tolist())


def predict(x, m):
    return (np.clip((x-m['mean']) / m['scale'], -5., 5.) - m['center']) @ m['w'] + m['bias']


def train(path, output):
    seed, y, parts = dataset(path)
    blocks = np.array_split(np.random.default_rng(526941).permutation(len(y)), 5)
    report = dict(seed=seed, targets=['reset_offset_z_mm', 'settled_world_z_mm'], mean=y.mean(0).tolist(), models={})
    for name, x in parts.items():
        scores = []
        for alpha in (.01, .1, 1.):
            err = []
            for val in blocks:
                tr = np.setdiff1d(np.arange(len(y)), val)
                pred = predict(x[val], fit(x[tr], y[tr], alpha))
                err.append(np.abs(pred-y[val]))
            scores.append(np.vstack(err).mean(0))
        alphas = np.asarray([.01,.1,1.])[np.argmin(scores, axis=0)]
        report['models'][name] = [dict(alpha=a, data=fit(x, y[:, k:k+1], a)) for k, a in enumerate(alphas)]
    output.write_text(json.dumps(report, indent=2))


def test(path, model_path, output):
    m = json.loads(model_path.read_text())
    seed, y, parts = dataset(path)
    assert seed != m['seed']
    rng = np.random.default_rng(428627)
    draw = rng.integers(len(y), size=(5000,len(y)))
    errors = dict(constant=np.abs(y - m['mean']))
    for name, x in parts.items():
        pred = np.column_stack([predict(x, v['data'])[:,0] for v in m['models'][name]])
        errors[name] = np.abs(y - pred)
    diff = errors['fusion'] - errors['encoder']
    ci = np.quantile(diff[draw].mean(1), [.025,.975], axis=0).T
    summary = dict(seed=seed, training_seed=m['seed'], n=len(y), targets=m['targets'],
                   mae_mm={k:v.mean(0).tolist() for k,v in errors.items()},
                   p90_abs_error_mm={k:np.quantile(v,.9,axis=0).tolist() for k,v in errors.items()},
                   fusion_minus_encoder_mae_ci_mm=ci.tolist())
    output.write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    for name, args in [('fit', ('data','out')), ('test', ('data','model','out'))]:
        p = sub.add_parser(name)
        for arg in args:
            p.add_argument(arg, type=Path)
    a = parser.parse_args()
    if a.mode == 'fit':
        train(a.data, a.out)
    else:
        test(a.data, a.model, a.out)
