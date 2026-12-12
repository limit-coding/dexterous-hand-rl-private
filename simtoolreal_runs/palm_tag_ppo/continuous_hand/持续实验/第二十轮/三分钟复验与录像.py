"""Collect independent long PPO runs and render the preselected median passing trajectory."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

folder = Path(__file__).resolve().parent
root = folder.parents[1]
sys.path.insert(0, str(root))
from endurance_progress import summarize
from pad_clearance_compare import evaluate
from palm_mesh_review import analyze
from pool_cycle_endurance import pool

remote = '3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
short = 'fusion_spawnppo18_618734'
long = ['fusion_fixturelong20_A', 'fusion_fixturelong20_B']
reports = [folder / (stem + '.json') for stem in long]


def sync():
    patterns = ['fusion_fixturelong20*.json', 'fusion_fixturelong20*_successful_poses.npz',
                long[0] + '_video.npz', short + '.json', short + '_video.json', short + '_video.npz']
    subprocess.run(['rsync', '-az', '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=8',
                    *['--include=' + i for i in patterns], '--exclude=*', remote, str(folder) + '/'],
                   check=True, timeout=240)


def render(stem, label):
    source = folder / (stem + '.json')
    if not source.exists():
        return
    data = json.loads(source.read_text())
    condition = 'fixture_scan' if data['steps'] == 9000 else 'update_12_scan'
    arm = next(r for r in data['rows'] if r['condition'] == condition)
    out = folder / label
    out.mkdir(exist_ok=True)
    verified = out / '复核结果.json'
    if verified.exists():
        return
    passed = np.flatnonzero(arm['passed'])
    if not len(passed):
        verified.write_text(json.dumps(dict(seed=data['seed'], n=data['n'], passed=0)))
        return
    source_video = folder / (stem + '_video.npz')
    meta = source_video.with_suffix('.json')
    if not source_video.exists() or not meta.exists():
        return
    note = json.loads(meta.read_text())
    turns = np.array(arm['turns'])[passed]
    candidate = int(passed[np.abs(turns - np.median(turns)).argmin()])
    assert candidate == note['original_trial'] and note['condition'] == condition
    for source in (source_video, meta):
        target = out / source.name
        if not target.exists():
            target.symlink_to(os.path.relpath(source, out))
    for tool in ('pad_video_review.py', 'replay.py'):
        subprocess.run([sys.executable, str(root/tool), str(out/source_video.name)], check=True)
    seconds = data['steps'] // 50
    movie = out / f'连续拨动{seconds}秒.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(movie), '-f', 'null', '-'], check=True)
    verified.write_text(json.dumps(dict(seed=data['seed'], n=data['n'], passed=len(passed),
                                        trial=candidate, seconds=seconds, full_decode=True), indent=2))


def review_long():
    for stem in long:
        for sec in (60, 120, 180):
            minute = folder / (stem + f'_{sec}s.json')
            if minute.exists():
                summarize(json.loads(minute.read_text()))
        arc = folder / (stem + '_successful_poses.npz')
        if arc.exists() and not arc.with_name(arc.stem + '_clearance.json').exists():
            analyze(arc)
    if all(p.exists() for p in reports):
        parent = json.loads((folder.parent/'第十八轮/fusion_spawnfixture18_select.json').read_text())['checkpoint_sha256']
        selected = hashlib.sha256((folder.parent/'第十八轮/fusion_spawnppo18_iter12.pt').read_bytes()).hexdigest()
        for path, seed in zip(reports, (614839, 375461)):
            d = json.loads(path.read_text())
            assert (d['seed'], d['steps'], d['n']) == (seed, 9000, 128)
            assert d['compared_sha256'] == [parent, selected] and d['shift_mm'] == [-.6,6.6,5.1]
            assert [r['schedule'] for r in d['rows']] == ['scan', 'scan']
            m = json.loads(path.with_name(path.stem+'_180s.json').read_text())
            for r, ids in zip(d['rows'], m['layout']):
                np.testing.assert_array_equal(r['passed'], np.array(m['minutes'][-1]['cumulative_passed'])[ids])
        summary = pool([folder/(s+'_180s.json') for s in long])
        (folder/'专项PPO三分钟两批.json').write_text(json.dumps(summary, indent=2))
        if all(p.with_name(p.stem+'_successful_poses_clearance.json').exists() for p in reports):
            names = ['parent_scan','fixture_scan']
            clear = evaluate(reports, names, [names], steps=9000)
            (folder/'专项PPO三分钟避掌.json').write_text(json.dumps(clear, indent=2))


if __name__ == '__main__':
    video_names = ['专项PPO一分钟录像', '专项PPO三分钟录像']
    while True:
        try:
            sync()
            review_long()
            for name, label in zip([short, long[0]], video_names):
                render(name, label)
            if (folder/'专项PPO三分钟避掌.json').exists() and all((folder/i/'复核结果.json').exists() for i in video_names):
                break
        except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
            print(exc, flush=True)
        time.sleep(50)
