"""Verify frozen selection and measure completed rotations with physical palm clearance."""
import argparse
import json
from pathlib import Path
import numpy as np

CONTACTS = ('original', 'palm_cube_pair_disabled')
NAMES = [f'candidate_{i}_{c}' for i in range(2) for c in CONTACTS]


def read(path):
    return json.loads(path.read_text())


def measurements(path, selection):
    data = read(path)
    clearance = read(path.with_name(path.stem + '_successful_poses_clearance.json'))
    assert data['seed'] == clearance['seed'] and data['seed'] != selection['seed']
    assert data['mode'] == 'validate' and data['steps'] == 3000 and data['radius_mm'] == .5
    assert data['previous']==selection['source_stem']
    chosen = max(selection['candidates'][1:], key=lambda c: c['worst_utility'])['setting']
    assert [r['condition'] for r in data['rows']] == NAMES
    assert len(clearance['arms']) == len(clearance['trials']) == len(clearance['minimum_mm'])
    assert set(clearance['arms']) <= set(NAMES)
    values = {}
    for row in data['rows']:
        name = row['condition']
        passed, drops, invalid = [np.asarray(row[k], bool) for k in ('passed','drops','invalid')]
        np.testing.assert_array_equal(passed, ~(drops | invalid) & (np.array(row['min2']) >= 15)
                                      & (np.array(row['turns']) >= 6) & (np.array(row['last10']) >= 1))
        assert len(passed) == data['n'] and row['setting'] == ([0.]*len(chosen) if name.startswith('candidate_0_') else chosen)
        use = np.asarray(clearance['arms']) == name
        ids = np.asarray(clearance['trials'], int)[use]
        np.testing.assert_array_equal(np.sort(ids), np.flatnonzero(passed))
        gap = np.full(data['n'], np.nan)
        gap[ids] = np.array(clearance['minimum_mm'])[use]
        assert np.isfinite(gap[ids]).all()
        if 'certified' in row:
            certified=np.asarray(row['certified'],bool)
            np.testing.assert_array_equal(certified,passed & (np.asarray(row['minimum_plane_mm'])>1.01))
            assert np.all(gap[certified]>1.)
        values[name] = dict(passed=passed, dropped=drops, clear_1mm=gap>1,
                            clear_positive=gap>0, overlaps_1mm=gap< -1)
    return data['seed'], values


def review(selection, paths):
    samples = [measurements(p, selection) for p in paths]
    assert len({s for s, _ in samples}) == len(samples)
    rng = np.random.default_rng(380721)
    n = sum(len(v[NAMES[0]]['passed']) for _,v in samples)
    rows = {name: {k: sum(int(v[name][k].sum()) for _,v in samples)
                  for k in samples[0][1][name]} for name in NAMES}
    effects = {}
    for cond in CONTACTS:
        effects[cond] = {}
        for key in rows[NAMES[0]]:
            diffs = [(v['candidate_1_'+cond][key].astype(int) - v['candidate_0_'+cond][key])
                     for _,v in samples]
            boot = sum(rng.choice(d, size=(12000,len(d))).sum(1) for d in diffs)*100/n
            effects[cond][key] = dict(difference_pp=100*sum(int(d.sum()) for d in diffs)/n,
                                      ci_pp=np.quantile(boot,[.025,.975]).tolist())
    return dict(seeds=[s for s,_ in samples], starts_per_arm=n, counts=rows, paired_effects=effects)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('selection', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('validation', type=Path, nargs='+')
    a = p.parse_args()
    result = review(dict(read(a.selection),source_stem=a.selection.stem), a.validation)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result['starts_per_arm'],result['counts'])
