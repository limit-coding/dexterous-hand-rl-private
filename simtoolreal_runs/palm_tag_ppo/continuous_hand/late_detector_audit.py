"""Run the frozen stall detector causally after one fully qualified minute."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from fit_steady_stall import hand_features


def audit(data_path, model_path, output):
    spec = json.loads(model_path.read_text())
    model = spec['model']
    with np.load(data_path) as z:
        signals = z['hand']
        delta = z['delta']
        ends = z['first_end']
        first_ok, _, full_ok = z['minute_passed']
        seed = int(z['seed'])
        np.testing.assert_array_equal(z['ticks'], np.arange(0, 9000, 5))
    assert seed not in (spec['train_seed'], spec['test_seed'])
    c = np.vstack((np.zeros(len(ends)), np.cumsum(np.rad2deg(delta.astype(float)), axis=0)))
    ticks = np.arange(3100, 8901, 10)
    p = []
    for t in ticks:
        x = hand_features(signals[t//5-19:t//5+1])
        z = np.clip((x - model['mean']) / model['scale'], -5., 5.)
        p.append(expit(np.einsum('ij,j->i', z, model['coef']) + model['bias']))
    high = np.asarray(p) > model['threshold']
    alarm = np.zeros_like(high)
    alarm[2:] = high[:-2] & high[1:-1] & high[2:]
    live = (ends < 0) | (ends > ticks[:, None])
    eligible = live & first_ok
    alarm &= eligible
    evaluable = ((ends < 0) | (ends > ticks[:, None]+100)) & first_ok
    y = (c[ticks] - c[ticks-100] < 15.) & (c[ticks+100] - c[ticks] < 15.) & evaluable
    true_stall = y.any(0)
    ever_detected = (alarm & y).any(0)
    fired = alarm.any(0)
    first_correct = fired & y[alarm.argmax(0), np.arange(len(ends))]
    assert not np.any(y[:, full_ok])
    summary = dict(seed=seed, n=len(ends), first_minute_eligible=int(first_ok.sum()), full_success=int(full_ok.sum()),
                   confirmed_late_stall=int(true_stall.sum()), any_alarm_during_stall=int(ever_detected.sum()),
                   first_alarm_during_stall=int(first_correct.sum()), alerted=int(fired.sum()),
                   full_success_with_false_alarm=int((full_ok & fired).sum()),
                   first_alarm_before_later_stall=int((true_stall & fired & (alarm.argmax(0) < y.argmax(0))).sum()),
                   first_alert_tick=np.where(fired, ticks[alarm.argmax(0)], -1).tolist(),
                   first_stall_tick=np.where(true_stall, ticks[y.argmax(0)], -1).tolist())
    output.write_text(json.dumps(summary, indent=2))
    print({k:v for k,v in summary.items() if isinstance(v, int)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('data', 'model', 'out'):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    audit(a.data, a.model, a.out)
