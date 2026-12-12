"""Audit the paired encoder-and-touch training and both held-out delay conditions."""
import hashlib
import json
import subprocess
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

here = Path(__file__).resolve().parent
out = here.parent
spec = spec_from_file_location('friction_summary', out.parent / '第三十二轮/掌面高摩擦/collect.py')
review = module_from_spec(spec)
spec.loader.exec_module(review)
prefix = 'fusion_ageppo33'
target = out / '延迟触觉闭环两批.json'
remote = '3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
names = ['warm', 'ordinary', 'lagged']
warm = '44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
seeds = [491328, 865712]


def audit(stem, seed, n, steps, lag, arms, hashes):
    run = review.load(out / (stem + '.json'))
    assert (run['seed'], run['n'], run['steps']) == (seed, n, steps)
    assert run['extra_delivery_lag_ms'] == lag * 20 and run['delay_from_seconds'] == 12
    assert run['checked_actor_inputs'] == (steps - 30) // 5
    assert run['readback_envs'] == [n] * len(arms) and run['palm_pair'] == [.1, .8]
    assert run['finger_mu'] == [.65, .5, .5, .35, .5]
    assert [v['sha256'] for v in run['model_files']] == hashes
    assert [v['condition'] for v in run['rows']] == arms
    with np.load(out / (stem + '_initial.npz')) as initial:
        assert int(initial['seed']) == seed and initial['layout'].shape == (len(arms), n)
        for key in ('pose', 'joints'):
            ref = initial[key]
            np.testing.assert_array_equal(ref, np.broadcast_to(ref[0], ref.shape))
        jitter = initial['jitter_m'].copy()
    modes = np.load(out / (stem + '_modes.npy'))
    assert modes.shape == (len(arms) * n,) and np.all(modes == 0)
    for row, sha in zip(run['rows'], hashes):
        assert row['checkpoint_sha256'] == sha
        if steps == 3000:
            assert not any(row['invalid'])
        changed = np.array(row['changed_frames'])
        assert changed.shape == (n,) and np.all((changed >= 0) & (changed <= steps - 600))
        assert bool(changed.max() > 0) == bool(lag)
        np.testing.assert_array_equal(np.array(row['first_drop_tick']) > 0, row['drops'])
    return run, jitter


def collect():
    patterns = ['*.json', '*_iter*.pt', '*_initial.npz', '*_modes.npy', '*_successful_poses.npz']
    subprocess.run(['rsync', '-az', '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=12',
                    *['--include=' + prefix + pattern for pattern in patterns],
                    '--exclude=*', remote, str(out) + '/'], check=True, timeout=320)
    final = [warm]
    starts = {}
    for branch, lag in zip(names[1:], (0, 10)):
        prev = warm
        for it in range(1, 5):
            stem = f'{prefix}_{branch}_train_{it}'
            ck = out / f'{prefix}_{branch}_iter{it:02}.pt'
            if not (out / (stem + '.json')).exists() or not ck.exists():
                return
            run, jitter = audit(stem, 619482 + it * 167, 96, 1800, lag, [branch], [prev])
            if it in starts:
                np.testing.assert_array_equal(jitter, starts[it])
            starts[it] = jitter
            tr = run['training']
            assert tr['valid_decisions'] > 0 and tr['frozen_decisions'] == 114 and tr['decision_steps'] == 240
            prev = hashlib.sha256(ck.read_bytes()).hexdigest()
        final.append(prev)
    result = {}
    paired_starts = {}
    for lag in (10, 0):
        batches = []
        paths = []
        for label, seed in zip('AB', seeds):
            stem = f'{prefix}_{label}_{lag}'
            if not all((out / (stem + ext)).exists() for ext in
                       ('.json', '_gates.json', '_ground.json', '_quiet.json', '_successful_poses.npz')):
                return
            run, jitter = audit(stem, seed, 96, 3000, lag, names, final)
            if seed in paired_starts:
                np.testing.assert_array_equal(paired_starts[seed], jitter)
            paired_starts[seed] = jitter
            gates = review.load(out / (stem + '_gates.json'))
            quiet = review.load(out / (stem + '_quiet.json'))
            assert gates['seed'] == quiet['seed'] == seed and quiet['names'] == names
            assert min(review.load(out / (stem + '_ground.json'))['floor_clearance_lower_bound_mm']) > 2
            scores = {'passed': [], 'dropped': [], 'late_quiet': [], 'eligible_at_switch': []}
            for j, (row, gate) in enumerate(zip(run['rows'], gates['rows'])):
                assert gate['condition'] == names[j]
                slow = np.array(gate['first_slow_end_tick'])
                drop = np.array(gate['first_drop_tick'])
                passed = (slow > 3000) & (drop > 3000) & (np.array(row['turns']) >= 6) & (np.array(row['last10']) >= 1)
                np.testing.assert_array_equal(passed, row['passed'])
                np.testing.assert_array_equal(passed, [v['passed'] for v in quiet['trials'][j]])
                scores['passed'].append(passed)
                scores['dropped'].append(drop <= 3000)
                scores['eligible_at_switch'].append((slow > 600) & (drop > 600))
                scores['late_quiet'].append([v['late_any'] for v in quiet['trials'][j]])
            arc = out / (stem + '_successful_poses.npz')
            if not arc.with_name(arc.stem + '_clearance.json').exists():
                review.analyze(arc)
            paths.append(out / (stem + '.json'))
            batches.append({k: np.asarray(v, dtype=bool) for k, v in scores.items()})
        result[str(lag * 20)] = dict(metrics=review.pool(batches, names, [(1, 2), (0, 2)]),
            clearance=review.evaluate(paths, names, [('ordinary', 'lagged'), ('warm', 'lagged')]))
    review.save(target, dict(seeds=seeds, names=names, final_sha256=final, domains=result,
        primary='extra 200 ms from 12 s, strict 60 s success: lagged training minus matched ordinary training'))


if __name__ == '__main__':
    while not target.exists():
        try:
            collect()
        except (subprocess.SubprocessError, EOFError, BadZipFile, json.JSONDecodeError) as exc:
            print(exc, flush=True)
        if not target.exists():
            time.sleep(55)
