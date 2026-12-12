"""Measure target-to-feedback separation in the archived fused-controller traces."""
import argparse
import json
from pathlib import Path

import numpy as np

from count_rate_audit import calibration, counts


def analyze(path, cal, limit):
    with np.load(path) as data:
        ticks = data['ticks']
        np.testing.assert_array_equal(ticks, np.arange(0, 3000, 5))
        seed = int(data['seed'])
        passed = data['passed']
        hand = data['hand'][ticks >= 250][:, passed].astype(float)
    feedback = counts((hand[..., :7] + 1) / 2, cal)
    target = counts((hand[..., 7:14] + 1) / 2, cal)
    gap = target - feedback
    over = np.abs(gap) > limit
    return dict(seed=seed, successful_trials=int(passed.sum()), samples_per_trial=len(gap),
                fraction_any=float(over.any(axis=2).mean()),
                fraction_each=over.mean(axis=(0, 1)).tolist(),
                fraction_closing_ahead=(gap > limit).mean(axis=(0, 1)).tolist(),
                abs_counts_p99=np.quantile(np.abs(gap), .99, axis=(0, 1)).tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    cal = calibration()
    rows = [analyze(args.folder/'第八轮'/f'fusion_steady_sensing_{split}8.npz', cal, 1500)
            for split in ('fit', 'test')]
    out = dict(limit_counts=1500, channels=cal['channels'], rows=rows,
               sampled_hz=10, first_sample_s=5, last_sample_s=59.9)
    dest = args.folder/'第十一轮'/'成功回合的目标与反馈偏差.json'
    dest.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(json.dumps(out, indent=2))
