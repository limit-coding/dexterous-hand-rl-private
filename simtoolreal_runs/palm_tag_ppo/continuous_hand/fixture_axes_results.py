"""Select by screening cohort only and test the selected axis on fresh starts."""
import argparse
import json
from pathlib import Path

import numpy as np

from material_results import compare


def summarize(path):
    report = json.loads(path.read_text())
    rows = {row['condition']: row for row in report['rows']}
    assert set(rows) == {'wide', 'tight_x', 'tight_y', 'tight_z', 'tight_all'}
    rng = np.random.default_rng(42679)
    counts = {}
    for arm, row in rows.items():
        counts[arm] = {}
        for key in ('passed', 'drops'):
            outcome = np.asarray(row[key], dtype=bool)
            assert outcome.shape == (report['n'],)
            counts[arm][key] = dict(count=int(outcome.sum()),
                                    paired=compare(np.asarray(rows['wide'][key]), outcome, rng))
    return dict(seed=report['seed'], n=report['n'], arms=counts)


def analyze(screen, repeat):
    a, b = map(summarize, (screen, repeat))
    assert a['seed'] != b['seed']
    selected = max(('tight_x', 'tight_y', 'tight_z'),
                   key=lambda arm: (a['arms'][arm]['passed']['count'], -a['arms'][arm]['drops']['count']))
    row = b['arms'][selected]
    result = dict(screen=a, selected=selected, repeat=b,
                  validated=row['passed']['paired']['ci_pp'][0] > 0 and
                  row['drops']['count'] <= b['arms']['wide']['drops']['count'])
    repeat.with_name('fixture_axes9_effects.json').write_text(json.dumps(result, indent=2))
    print(selected, row, result['validated'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('screen', 'repeat'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    analyze(args.screen, args.repeat)
