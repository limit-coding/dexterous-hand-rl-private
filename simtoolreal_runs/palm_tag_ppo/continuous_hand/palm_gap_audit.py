"""Check palm-tag reacquisitions against independently measured external rotation during each gap."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def increments(quat):
    rotations = Rotation.from_quat(quat)
    return np.rad2deg((rotations[1:] * rotations[:-1].inv()).as_rotvec()[:, 0])


def analyze(path):
    with np.load(path) as data:
        time, palm, external = (data[k] for k in ('time_s', 'palm', 'external'))
    seen = np.flatnonzero(np.isfinite(palm).all(1))
    external_valid = np.isfinite(external).all(1)
    gaps = []
    for left, right in zip(seen[:-1], seen[1:]):
        if right - left <= 1:
            continue
        row = dict(last_seen_s=time[left], seen_again_s=time[right], missing_frames=int(right - left - 1))
        row['palm_endpoint_deg'] = float(increments(palm[[left, right], 3:])[0])
        if external_valid[left:right + 1].all():
            dx = increments(external[left:right + 1, 3:])
            row['external_net_deg'] = float(dx.sum())
            row['peak_displacement_deg'] = float(np.max(np.abs(dx.cumsum())))
            row['endpoint_error_deg'] = row['palm_endpoint_deg'] - row['external_net_deg']
        gaps.append(row)
    verified = [g for g in gaps if 'external_net_deg' in g]
    angles = np.asarray([g['external_net_deg'] for g in verified])
    errors = np.abs([g['endpoint_error_deg'] for g in verified])
    summary = dict(gaps_with_both_palm_endpoints=len(gaps), externally_complete=len(verified),
                   external_net_deg_median=float(np.median(angles)), external_net_deg_max=float(angles.max()),
                   gaps_over_30_deg=int((angles > 30).sum()), gaps_over_90_deg=int((angles > 90).sum()),
                   gaps_over_180_deg=int((angles > 180).sum()), endpoint_abs_error_median_deg=float(np.median(errors)),
                   endpoint_abs_error_p95_deg=float(np.quantile(errors, .95)), worst_endpoint_error_deg=float(errors.max()),
                   greatest_motion=max(verified, key=lambda row: row['peak_displacement_deg']))
    path.with_name('掌部漏看期间的转角.json').write_text(json.dumps(dict(summary=summary, gaps=gaps), indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('samples', type=Path)
    analyze(p.parse_args().samples)
