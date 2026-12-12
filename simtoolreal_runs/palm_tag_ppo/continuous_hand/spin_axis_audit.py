"""Audit cube-axis tilt and twist using the full three-minute orientation trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np


def audit(path):
    report = json.loads(path.read_text())
    assert report['seconds'] == 180 and report['n'] > 0
    with np.load(path.with_name(path.name.replace('_180s.json', '_trace.npz'))) as z:
        pose, layout = z['pose'], z['layout']
    np.testing.assert_array_equal(layout, report['layout'])
    passed = np.asarray(report['minutes'][-1]['cumulative_passed'])
    projected = np.asarray(report['minutes'][-1]['turns'])
    rows = []
    for ids, (name, radius) in zip(layout, report['arms']):
        good = ids[passed[ids]]
        q = pose[:, good, 3:].astype(float)
        q /= np.linalg.norm(q, axis=2, keepdims=True)
        # Identity reset. Angle between the cube's local X axis and the fixed world X axis.
        tilt = np.rad2deg(2 * np.arcsin(np.clip(np.linalg.norm(q[:, :, 1:3], axis=2), 0, 1)))
        half_twist_norm = np.linalg.norm(q[:, :, [0, 3]], axis=2)
        angle = 2 * np.arctan2(q[:, :, 0], q[:, :, 3])
        twist = np.unwrap(np.vstack([np.zeros(len(good)), angle]), axis=0)[-1] / (2*np.pi)
        assert half_twist_norm.min() > .1
        row = dict(strategy=name, radius_mm=radius, successes=len(good),
                   median_of_trial_median_tilt_deg=float(np.median(np.median(tilt, axis=0))),
                   median_of_trial_p95_tilt_deg=float(np.median(np.quantile(tilt, .95, axis=0))),
                   median_fraction_within_15deg=float(np.median((tilt <= 15).mean(0))),
                   median_fraction_within_30deg=float(np.median((tilt <= 30).mean(0))),
                   median_of_trial_max_tilt_deg=float(np.median(tilt.max(0))),
                   max_tilt_deg=float(tilt.max()), twist_turns_median=float(np.median(twist)),
                   projected_turns_median=float(np.median(projected[good])),
                   median_twist_minus_projected_turns=float(np.median(twist-projected[good])))
        rows.append(row)
    dest = path.with_name(path.stem + '_axis.json')
    dest.write_text(json.dumps(dict(seed=report['seed'], rows=rows), indent=2))
    for row in rows:
        print(row)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('report', type=Path)
    audit(p.parse_args().report)
