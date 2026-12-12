"""Publish independently selected weights, then verify all paired three-minute trials."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from zipfile import BadZipFile

import numpy as np

folder = Path(__file__).resolve().parent
archive = folder.parent
source = archive / '第二十三轮'
sys.path.insert(0, str(folder.parents[1]))
from endurance_progress import summarize
from pad_clearance_compare import evaluate
from palm_mesh_review import analyze

remote = '3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/'
selection_seed = 516842
seeds = [968243, 473512]
arms = ['reference_scan', 'continued_scan', 'guard_scan']
pairs = [(arms[1], arms[2]), (arms[0], arms[2]), (arms[0], arms[1])]
reference = json.loads((folder/'避掌三分钟/smoke.json').read_text())['models'][0]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def sync(*args):
    subprocess.run(['rsync', '-az', '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=9', *args],
                   timeout=360, check=True)


def freeze():
    training_seeds = [857341 + 197*i for i in range(1, 9)]
    assert len(set(training_seeds + seeds + [selection_seed, 243817, 984165])) == 13
    assert sha(archive/'第十八轮'/reference['file']) == reference['sha256']
    models = [reference]
    provenance = {}
    for arm, prefix in [('continued','fusion_late21_continued'), ('guard','fusion_guard23_guard')]:
        path = source/f'fusion_guard23_{arm}_select.json'
        if not path.exists():
            return
        report = json.loads(path.read_text())
        assert (report['arm'], report['seed'], report['steps'], report['n']) == (arm, selection_seed, 1000, 128)
        assert report['model_files'][0] == reference and report['shift_mm'] == [-.6,6.6,5.1]
        ranks = report['ranking']
        assert [r['iteration'] for r in ranks] == [0, 4, 8]
        for rank, row in zip(ranks, report['rows'], strict=True):
            score = np.mean(row['passed']) + .6*np.mean(row['certified']) - .35*np.mean(row['drops'])
            np.testing.assert_allclose(rank['score'], score, atol=1e-12, rtol=0.)
        at = max([1, 2], key=lambda i: ranks[i]['score'])
        m = report['model_files'][at]
        assert m['iteration'] == ranks[at]['iteration'] and m['file'] == f"{prefix}_iter{m['iteration']:02d}.pt"
        weight = source/m['file']
        if not weight.exists():
            return
        assert sha(weight) == m['sha256']
        models.append(m)
        provenance[path.name] = sha(path)
    manifest = dict(smoke=False, models=models, selection_seed=selection_seed, selection_sha256s=provenance,
                    training_seeds=training_seeds, held_out_seeds=seeds)
    candidate = folder/'避掌三分钟/frozen.json'
    if candidate.exists():
        assert json.loads(candidate.read_text()) == manifest
    save(candidate, manifest)
    sync(*(str(source/m['file']) for m in models[1:]), remote+'guardlong24_src/weights/')
    sync(str(candidate), remote+'guardlong24_src/')
    for name in provenance:
        (folder/name).write_bytes((source/name).read_bytes())
    print('Published selected models', [m['sha256'] for m in models], flush=True)
    return manifest


def metrics(reports):
    rng = np.random.default_rng(193862)
    rows = []
    for minute in range(3):
        for measure in ['passed', 'dropped']:
            observations = []
            for data in reports:
                layout = np.array(data['layout'])
                drop = np.array(data['first_drop'])
                flags = (np.array(data['minutes'][minute]['cumulative_passed']) if measure == 'passed'
                         else (drop>=0) & (drop<=(minute+1)*3000))
                observations.append(flags[layout])
            by_seed = {str(d['seed']): o.sum(axis=1).tolist() for d, o in zip(reports, observations)}
            contrasts = []
            for a,b in pairs:
                diff = [v[arms.index(b)].astype(int)-v[arms.index(a)].astype(int) for v in observations]
                bootstrap = sum(rng.choice(x,(12000,len(x))).sum(1) for x in diff)/sum(map(len,diff))
                contrasts.append(dict(left=a, right=b, difference_pp=100*np.concatenate(diff).mean(),
                                      ci_pp=(100*np.quantile(bootstrap,[.025,.975])).tolist()))
            rows.append(dict(seconds=60*(minute+1), metric=measure, by_seed=by_seed,
                             counts=np.sum(list(by_seed.values()),axis=0).tolist(), contrasts=contrasts))
    return rows


def check_start(path, report, expected_layout=None):
    n, seed = report['n'], report['seed']
    with np.load(path) as z:
        assert int(z['seed']) == seed and z['pose'].shape==(3,n,7) and z['joints'].shape==(3,n,15)
        np.testing.assert_array_equal(z['offset_xyz_mm'],np.tile([-.6,6.6,5.1],(3,1)))
        assert np.abs(z['jitter_m']).max()<=.0005
        for key in ['pose','joints']:
            values = z[key]
            np.testing.assert_array_equal(values,np.broadcast_to(values[0],values.shape))
        if expected_layout is not None:
            np.testing.assert_array_equal(z['layout'],expected_layout)
    rng = np.random.default_rng(np.random.SeedSequence([seed,296]))
    np.testing.assert_array_equal(report['phase'],rng.random(n))


def review(manifest):
    sync('--include=fusion_guardlong24*.json','--include=fusion_guardlong24*_successful_poses.npz',
         '--include=fusion_guardlong24*_initial.npz',
         '--exclude=*',remote+'run/',str(folder)+'/')
    paths = [folder/f'fusion_guardlong24_{s}.json' for s in seeds]
    minutes = []
    for path, seed in zip(paths, seeds):
        minute_path = path.with_name(path.stem+'_180s.json')
        if not path.exists() or not minute_path.exists():
            continue
        report = json.loads(path.read_text())
        data = json.loads(minute_path.read_text())
        assert report['manifest'] == manifest and report['model_files'] == manifest['models']
        assert (report['seed'], report['n'], report['steps']) == (seed,128,9000)
        assert report['shift_mm'] == [-.6,6.6,5.1] and report['radius_mm']==.5 and len(report['phase'])==128
        assert (data['seed'],data['n'],data['seconds']) == (seed,128,180)
        assert data['arms'] == [[a,.5] for a in arms]
        check_start(path.with_name(path.stem+'_initial.npz'), report, data['layout'])
        check = summarize(data)
        for row, arm, model, ids in zip(report['rows'], arms, manifest['models'], data['layout'], strict=True):
            assert (row['condition'],row['checkpoint_sha256'],row['iteration']) == (arm,model['sha256'],model['iteration'])
            assert row['schedule']=='scan' and row['hold_ticks']==30 and row['finger_lag_ms']==[0,80,60,40,20]
            assert row['setting']==[1,.25,1.5] and 0<row['peak_motor_residual']<=.050001
            np.testing.assert_array_equal(row['passed'],np.array(data['minutes'][-1]['cumulative_passed'])[ids])
            np.testing.assert_array_equal(row['drops'],np.array(data['first_drop'])[ids]>=0)
        arc = path.with_name(path.stem+'_successful_poses.npz')
        if not arc.exists():
            continue
        if not arc.with_name(arc.stem+'_clearance.json').exists():
            analyze(arc)
        one = evaluate([path], arms, pairs, steps=9000)
        save(path.with_name(path.stem+'_复核.json'),dict(minutes=check,clearance=one))
        minutes.append(data)
    if len(minutes) == 2:
        save(folder/'三分钟避掌主对照.json',dict(manifest=manifest, arms=arms, minutes=metrics(minutes),
             clearance=evaluate(paths,arms,pairs,steps=9000)))
        return True


if __name__ == '__main__':
    manifest = None
    while not (folder/'三分钟避掌主对照.json').exists():
        try:
            if manifest is None:
                manifest = freeze()
            if manifest and review(manifest):
                break
        except (subprocess.SubprocessError, BadZipFile, EOFError, json.JSONDecodeError) as exc:
            print(exc,flush=True)
        time.sleep(55)
