"""Collect both studies and compare strictly paired unseen cohorts."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

folder = Path(__file__).resolve().parent
root = folder.parents[1]
sys.path.insert(0, str(root))
from pad_clearance_compare import evaluate
from palm_mesh_review import analyze as clearance
from pool_constrained_trials import pool

remote = '3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
studies = [
    ('fusion_support20', ['958471', '284963'], [958471, 284963], '支撑训练'),
    ('fusion_padsweep20', ['A', 'B'], [415827, 863519], '指腹四档摩擦'),
    ('fusion_fingermat20', ['A', 'B'], [716823, 249681], '指面材料'),
]


def write(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temp.replace(path)


def pull():
    patterns = [prefix + '_' + suffix for prefix, _, _, _ in studies
                for suffix in ('*.json', '*_successful_poses.npz', 'iter*.pt')]
    subprocess.run(['rsync', '-az', '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=8',
                    *['--include=' + p for p in patterns], '--exclude=*', remote, str(folder) + '/'],
                   check=True, timeout=240)


def diagnostics(reports, pairs):
    rng = np.random.default_rng(603285)
    values = []
    for a, b in pairs:
        for metric in ('early_drop', 'supported_frame_fraction'):
            changes = []
            for report in reports:
                columns = []
                for key in (a, b):
                    row = next(r for r in report['rows'] if r['condition'] == key)
                    if metric == 'early_drop':
                        tick = np.asarray(row['first_drop_tick'])
                        columns.append(((tick > 0) & (tick <= 210)).astype(float))
                    elif 'opposed_support_frames' in row:
                        # Count terminal and all subsequent missing samples as unsupported.
                        columns.append(np.asarray(row['opposed_support_frames']) / 20)
                if len(columns) == 2:
                    changes.append(columns[1] - columns[0])
            if changes:
                draws = np.mean([rng.choice(d, (12000, len(d))).mean(1) for d in changes], axis=0)
                values.append(dict(left=a, right=b, metric=metric, by_seed_pp=[100*d.mean() for d in changes],
                                   difference_pp=float(100*np.mean(changes)),
                                   ci_pp=(100*np.quantile(draws,[.025,.975])).tolist()))
    return values


def review(prefix, labels, seeds, title):
    paths = [folder / (prefix + '_' + s + '.json') for s in labels]
    for path in paths:
        arc = path.with_name(path.stem + '_successful_poses.npz')
        if arc.exists() and not arc.with_name(arc.stem + '_clearance.json').exists():
            clearance(arc)
    if not all(p.exists() for p in paths):
        return
    reports = [json.loads(p.read_text()) for p in paths]
    assert [r['seed'] for r in reports] == seeds
    summary = pool(paths, seeds)
    pairs = [(c['left'], c['right']) for c in summary['contrasts']]
    if 'model_files' in reports[0]:
        assert reports[0]['model_files'] == reports[1]['model_files']
        for model in reports[0]['model_files'][1:]:
            source = folder if model['label'] == 'support' else folder.parent / '第十八轮'
            assert hashlib.sha256((source / model['file']).read_bytes()).hexdigest() == model['sha256']
        assert reports[0]['support_ticks'] == reports[1]['support_ticks'] == [31, 50]
    summary['handoff_comparisons'] = diagnostics(reports, pairs)
    write(folder / (title + '两批.json'), summary)
    if all(p.with_name(p.stem + '_successful_poses_clearance.json').exists() for p in paths):
        names = [r['condition'] for r in reports[0]['rows']]
        write(folder / (title + '全程避掌.json'), evaluate(paths, names, pairs))


if __name__ == '__main__':
    while not all((folder / (title + '全程避掌.json')).exists() for _, _, _, title in studies):
        try:
            pull()
            for study in studies:
                review(*study)
        except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
            print(exc, flush=True)
        time.sleep(50)
