"""Compare the frozen steady adjustment within each starting controller and hold condition."""
import argparse
import json
from pathlib import Path

import numpy as np
from palm_clearance import mesh_gaps


def compare(path):
    report = json.loads(path.read_text())
    arms = {(any(r['weights']), any(r['steady_adjustment'])): r for r in report['ranking']}
    results = []
    with np.load(path.with_name(path.stem + '_trace.npz')) as trace:
        layout = trace['layout']
        pose = trace['pose']
    for h, hold in enumerate(report['holds_ticks']):
        ticks = np.arange(hold + 215, len(pose) + 1, 5)
        for changed_start in (False, True):
            before, after = (arms[changed_start, steady] for steady in (False, True))
            a, b = (r['rows'][h] for r in (before, after))
            both = np.asarray(a['passed']) & b['passed']
            near = []
            for arm in (before, after):
                ids = layout[h, arm['lane_group'], both]
                gaps = mesh_gaps(pose[(ticks - 1)[:, None], ids], np.ones(len(ids), bool))
                near.append((gaps <= 2.).mean(0))
            delta = near[1] - near[0]
            rng = np.random.default_rng(72546)
            ci = np.quantile(rng.choice(delta, (5000,len(delta))).mean(1), [.025,.975])
            results.append(dict(hold_s=round(hold*.02,2), changed_start=changed_start,
                                trials=report['n'], passes=[sum(x['passed']) for x in (a,b)],
                                drops=[sum(x['drops']) for x in (a,b)], shared=int(both.sum()),
                                near_percent=[100*x.mean() for x in near],
                                near_difference_ci_pp=(100*ci).tolist(), first_sample_s=ticks[0]*.02))
    dest = path.with_name(path.stem + '_clearance.json')
    dest.write_text(json.dumps(dict(seed=report['seed'],sample_hz=10,rows=results),indent=2))
    for r in results:
        print(r, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('report',type=Path)
    compare(parser.parse_args().report)
