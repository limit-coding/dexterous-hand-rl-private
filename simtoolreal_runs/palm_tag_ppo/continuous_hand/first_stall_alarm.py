"""Measure what is true on the first actionable hand-only alarm in a full rollout."""
import argparse
import json
from pathlib import Path

import numpy as np

from fit_steady_stall import dataset, sustained


def audit(path, spec_path, out):
    data = dataset(path)
    spec = json.loads(spec_path.read_text())
    assert data['seed'] == spec['test_seed']
    model = spec['model']
    ids = np.arange(len(data['passed']))
    ticks = data['ticks']
    with np.load(path) as z:
        end = z['first_end']
    # The intervention sees the current live bit, without looking two seconds into the future.
    alive = (end < 0) | (end > ticks[:,None])
    alerts = (sustained(data, model, ids) > model['threshold']) & alive & (ticks[:,None] <= 2600)
    first = alerts.argmax(0)
    fired = alerts.any(0)
    y = data['y']
    near = np.zeros(len(ids), bool)
    for lane in ids[fired]:
        t = first[lane]
        near[lane] = y[t:t+6,lane].any()
    result = dict(seed=data['seed'], n=len(ids), triggered=int(fired.sum()),
                  first_alarm_confirmed=int((fired & y[first,ids]).sum()),
                  first_alarm_confirmed_within_one_second=int(near.sum()),
                  triggers_in_successful_trials=int((fired & data['passed']).sum()),
                  triggers_with_terminal_in_next_two_seconds=int((fired & (end > 0) & (end <= ticks[first]+100)).sum()))
    out.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('data','model','out'):
        parser.add_argument(name,type=Path)
    a = parser.parse_args()
    audit(a.data,a.model,a.out)
