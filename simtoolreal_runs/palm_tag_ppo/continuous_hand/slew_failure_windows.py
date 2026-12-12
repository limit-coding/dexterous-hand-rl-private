"""Locate first slow windows and measure subsequent progress in retained cubes."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def analyze(path):
    report = json.loads(path.read_text())
    with np.load(path.with_name(path.stem + '_trace.npz')) as archive:
        pose, layout = archive['pose'], archive['layout']
    rows = []
    for group, ids in zip(report.get('ranking', report.get('rows')), layout):
        kept = ~np.asarray(group['drops']) & ~np.asarray(group['invalid'])
        q = pose[:, ids[kept], 3:]
        n = q.shape[1]
        rot = Rotation.from_quat(q.reshape(-1, 4))
        before = Rotation.concatenate([Rotation.identity(n), rot[:-n]])
        dx = (rot * before.inv()).as_rotvec().reshape(-1, n, 3)[:, :, 0]
        cum = np.vstack((np.zeros(n), dx.cumsum(0)))
        windows = np.rad2deg(cum[100:] - cum[:-100])
        np.testing.assert_allclose(windows.min(0), np.asarray(group['min2'])[kept], atol=.02)
        missed = windows.min(0) < 15
        first = (windows[:, missed] < 15).argmax(0) * .02 + 2 if missed.any() else np.zeros(0)
        last10 = (cum[-1] - cum[-501]) / (2 * np.pi)
        turns = cum[-1]/(2*np.pi)
        rows.append(dict(cps=group.get('cps'), entry=group.get('entry'), retained=int(n), retained_slow=int(missed.sum()),
                         first_by_5s=int((first <= 5).sum()), first_by_10s=int((first <= 10).sum()),
                         median_first_s=float(np.median(first)) if len(first) else None,
                         slow_but_last10_qualified=int((missed & (last10>=1)).sum()),
                         retained_missed_6turns=int((turns<6).sum()),
                         retained_missed_last10=int((last10<1).sum())))
    out = dict(seed=report['seed'], rows=rows)
    path.with_name(path.stem + '_windows.json').write_text(json.dumps(out, indent=2))
    print(rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('report', type=Path)
    analyze(p.parse_args().report)
