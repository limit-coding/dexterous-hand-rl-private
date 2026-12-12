"""Estimate recovery after alarm with contemporaneous randomized controls."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact


def contrast(outcome, assigned, mask, rng):
    samples = [outcome[mask & (assigned == group)] for group in (False, True)]
    counts = [int(v.sum()) for v in samples]
    sizes = [len(v) for v in samples]
    if min(sizes) == 0:
        return dict(counts=counts, sizes=sizes)
    # Independent randomized arms. A resample contains one value per start.
    p = [s.mean() for s in samples]
    boot = [rng.binomial(n, prop, size=10000) / n for n, prop in zip(sizes, p)]
    return dict(counts=counts, sizes=sizes, difference_pp=float(100 * (p[1] - p[0])),
                ci_pp=(100 * np.quantile(boot[1] - boot[0], [.025, .975])).tolist(),
                exact_p=float(fisher_exact([[k, n-k] for k, n in zip(counts, sizes)])[1]))


def audit(path):
    r = json.loads(path.read_text())
    alarm, drop, end, assign = (np.array(r[k]) for k in ('alarm_tick', 'first_drop', 'first_end', 'treatment'))
    triggered = alarm >= 0
    assert np.all((alarm[triggered] >= 250) & (alarm[triggered] <= 2600))
    with np.load(path.with_name(path.stem + '_trace.npz')) as z:
        c = np.vstack([np.zeros(len(end)), np.cumsum(z['delta'].astype(float) * 180 / np.pi, axis=0)])
    recovered = np.zeros(len(end), bool)
    already_slow = np.zeros(len(end), bool)
    for j in np.flatnonzero(triggered):
        t = alarm[j]
        # Start the first window two seconds after the alert. End the last at eight.
        ends = np.arange(t + 200, t + 401)
        recovered[j] = ((end[j] < 0 or end[j] > t + 400)
                        and np.min(c[ends, j] - c[ends - 100, j]) >= 15.)
        already_slow[j] = c[t, j] - c[t - 100, j] < 15.
    recent_drop = (drop > alarm) & (drop <= alarm + 400)
    rng = np.random.default_rng(274916)
    results = dict(seed=r['seed'], alert_rate=contrast(triggered, assign, np.ones_like(triggered), rng),
                   post_alert_recovery=contrast(recovered, assign, triggered, rng),
                   post_alert_drop=contrast(recent_drop, assign, triggered, rng),
                   recovery_when_already_slow=contrast(recovered, assign, triggered & already_slow, rng),
                   overall_pass=contrast(np.array(r['passed']), assign, np.ones_like(triggered), rng))
    path.with_name(path.stem + '_effects.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('report', type=Path)
    audit(p.parse_args().report)
