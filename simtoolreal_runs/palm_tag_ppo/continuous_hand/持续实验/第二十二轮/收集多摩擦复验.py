"""Verify policy identity and retain paired 60 s friction tests and full-trajectory clearances."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from zipfile import BadZipFile

import numpy as np

folder = Path(__file__).resolve().parent
root = folder.parents[1]
sys.path.insert(0, str(root))
from pad_clearance_compare import evaluate
from palm_mesh_review import analyze
from pool_constrained_trials import pool

prefix = 'fusion_padtrain22'
seeds = (862714, 354981)
paths = [folder / f'{prefix}_{seed}.json' for seed in seeds]
remote = '3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'


def save(name, obj):
    path = folder / name
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(path)


def review():
    subprocess.run(['rsync', '-az', '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=10',
                    '--include=fusion_padtrain22*.json', '--include=fusion_padtrain22*_iter*.pt',
                    '--include=fusion_padtrain22*_successful_poses.npz', '--exclude=*',
                    remote, str(folder)+'/'], check=True, timeout=220)
    for path in paths:
        archive = path.with_name(path.stem+'_successful_poses.npz')
        if path.exists() and archive.exists() and not archive.with_name(archive.stem+'_clearance.json').exists():
            analyze(archive)
    if not all(p.exists() for p in paths):
        return
    reports = [json.loads(p.read_text()) for p in paths]
    assert [r['seed'] for r in reports] == list(seeds)
    models = reports[0]['model_files']
    assert models == reports[1]['model_files']
    for model, branch in zip(models, ('warm', 'constant', 'varied')):
        if branch == 'warm':
            weight = folder.parent/'第十八轮'/model['file']
        else:
            selection = json.loads((folder/f'{prefix}_{branch}_select.json').read_text())
            assert selection['seed'] == 587362 and selection['seed'] not in seeds
            iteration = max(selection['ranking'][1:], key=lambda r:r['score'])['iteration']
            assert model['file'] == f'{prefix}_{branch}_iter{iteration:02d}.pt'
            weight = folder/model['file']
        assert hashlib.sha256(weight.read_bytes()).hexdigest() == model['sha256']
    summary = pool(paths, seeds)
    summary['models'] = models
    for i, arm in enumerate(summary['rows']):
        rows = [r['rows'][i] for r in reports]
        tick = np.concatenate([r['first_drop_tick'] for r in rows])
        arm['drops_first_4p2s'] = int(((tick > 0) & (tick <= 210)).sum())
        intact = np.concatenate([~(np.asarray(r['drops']) | np.asarray(r['invalid'])) for r in rows])
        turns = np.concatenate([r['turns'] for r in rows])
        arm['held_to_end'] = int(intact.sum())
        arm['median_turns_if_held'] = float(np.median(turns[intact])) if intact.any() else None
    save('多摩擦训练两批.json', summary)
    if all(p.with_name(p.stem+'_successful_poses_clearance.json').exists() for p in paths):
        names = [r['condition'] for r in summary['rows']]
        pairs = [(r['left'], r['right']) for r in summary['contrasts']]
        save('多摩擦训练全程避掌.json', evaluate(paths, names, pairs))


if __name__ == '__main__':
    while not (folder/'多摩擦训练全程避掌.json').exists():
        try:
            review()
        except (subprocess.SubprocessError, EOFError, BadZipFile, json.JSONDecodeError) as exc:
            print(exc, flush=True)
        time.sleep(50)
