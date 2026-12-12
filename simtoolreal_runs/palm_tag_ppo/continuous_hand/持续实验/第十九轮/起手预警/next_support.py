"""Predict a geometric support gap in the 100 ms following a hand-only decision."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from hand_warning import TICKS, features, fit, from_actor, observations, predict
from opposed_support import distances, support

folder = Path(__file__).resolve().parents[1]
old = folder.parent / '第十八轮'


def samples(base, tick, check_actor):
    h, first, seed = observations(base)
    if check_actor:
        actual = from_actor(base)
        np.testing.assert_allclose(h, actual, atol=4e-5, rtol=0)
        h = actual
    future = np.arange(tick + 1, tick + 6)
    observed_seed, drop_ticks, ids, gap, radial = distances(base.with_name(base.name + '_startup.npz'), future)
    assert observed_seed == seed
    np.testing.assert_array_equal(first, drop_ticks)
    # Loss of the object within the prediction horizon is always a failed handoff.
    eligible = np.flatnonzero((first < 0) | (first > tick))
    failed = (first > tick) & (first <= future[-1])
    np.testing.assert_array_equal(ids, eligible[~failed[eligible]])
    _, opposed = support(gap, radial, 'pads')
    failed[ids] = (~opposed.any(-1)).sum(0) >= 3
    return h[TICKS.index(tick), eligible], failed[eligible], seed


def metrics(model, x, y):
    p = predict(model, x)
    flagged = p >= model['threshold']
    n1, n0 = int(y.sum()), int((~y).sum())
    return dict(positive=n1, negative=n0, detected=int((flagged & y).sum()),
                false_alarm=int((flagged & ~y).sum()), brier=float(np.mean((p-y)**2)),
                auc=float((rankdata(p)[y].sum()-n1*(n1+1)/2)/(n1*n0)))


def main():
    train = old / 'fusion_spawnfixture18_B'
    tests = [folder / f'fusion_warning19_{s}' for s in (815349, 432685)] + [old / 'fusion_spawnfixture18_longA']
    result = {}
    models = {}
    for tick in (40, 50, 60):
        h, y, seed = samples(train, tick, False)
        assert seed == 294671
        models[tick] = {kind: fit(features(h, kind), y) for kind in ('encoder', 'combined')}
        result[tick] = []
        for p in tests:
            h, y, other = samples(p, tick, True)
            assert other != seed
            scores = {k: metrics(m, features(h, k), y) for k, m in models[tick].items()}
            result[tick].append(dict(seed=other, scores=scores))
    record = dict(train_seed=294671, primary_tick=40, models=models)
    (folder / '换指支撑预测冻结模型.json').write_text(json.dumps(record, indent=2, allow_nan=False))
    (folder / '换指支撑预测三批.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result[40])


if __name__ == '__main__':
    main()
