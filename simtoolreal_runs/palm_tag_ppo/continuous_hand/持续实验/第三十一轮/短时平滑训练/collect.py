"""Confirm sensor timing, paired initial conditions, PPO lineage, and minute-level endpoints."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
from zipfile import BadZipFile
import numpy as np

here = Path(__file__).resolve().parent
folder = here.parent
sys.path.insert(0, str(here.parents[2]))
from palm_mesh_review import analyze
from pad_clearance_compare import evaluate

name = 'fusion_smooth31'
target = folder/'短时平滑训练两批.json'
warm = '44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'

def load(stem):
    return json.loads((folder/(stem+'.json')).read_text())

def align(stem, arms, n, seed):
    with np.load(folder/(stem+'_initial.npz')) as z:
        assert int(z['seed']) == seed
        for key in ('pose','joints'):
            v = z[key]
            assert v.shape[:2] == (arms,n)
            np.testing.assert_array_equal(v, np.broadcast_to(v[0],v.shape))

def review():
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=12 -o BatchMode=yes',
        *['--include='+name+i for i in ['*.json','*_initial.npz','*_iter*.pt','*_successful_poses.npz']],
        '--exclude=*','3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(folder)+'/'],check=True,timeout=250)
    if not (folder/(name+'_shortmotion.json')).exists():
        return
    hashes = [warm]
    for branch in ('ordinary','smooth'):
        prev = warm
        for it in range(1,5):
            head = name+'_'+branch
            stem = head+'_train_'+str(it)
            r = load(stem)
            seed = 364512+it*157
            assert r['model_files'][0]['sha256'] == prev and r['rows'][0]['pad_mu'] == .8
            assert (r['n'],r['seed'],r['steps']) == (96,seed,1800)
            assert r['training']['valid_decisions']>0 and r['post_landmark_decisions']==240
            assert r['training']['decision_steps']==240 and r['training']['frozen_decisions']==114
            assert (r['maximum_total_abs_extra_reward']>0)==(branch=='smooth')
            align(stem,1,96,seed)
            prev = hashlib.sha256((folder/(head+'_iter%02d.pt'%it)).read_bytes()).hexdigest()
        hashes.append(prev)
    motion = load(name+'_shortmotion')
    paths = []
    seeds = [618375,924157]
    assert motion['seeds']==seeds
    for lab,seed in zip('AB',seeds,strict=True):
        stem = name+'_'+lab
        paths.append(folder/(stem+'.json'))
        r = load(stem)
        gates = load(stem+'_gates')
        assert (r['n'],r['seed'],r['steps'])==(96,seed,3000)
        assert [m['sha256'] for m in r['model_files']]==hashes and gates['seed']==seed
        align(stem,6,96,seed)
        for row,gate in zip(r['rows'],gates['rows'],strict=True):
            assert row['condition']==gate['condition'] and row['finger_lag_ms']==[0,80,60,40,20]
            passed=(np.asarray(gate['first_drop_tick'])>3000)&(np.asarray(gate['first_slow_end_tick'])>3000)
            passed &= (~np.asarray(row['invalid']))&(np.asarray(row['turns'])>=6)&(np.asarray(row['last10'])>=1)
            np.testing.assert_array_equal(row['passed'],passed)
        arc=folder/(stem+'_successful_poses.npz')
        if not arc.with_name(arc.stem+'_clearance.json').exists():
            analyze(arc)
    names=list(motion['groups'])
    contrasts=[(p['left'],p['right']) for p in motion['paired']]
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(primary='pad80_smooth versus pad80_ordinary, all-start fraction of post-12 s windows advancing more than 1 degree per 100 ms',
        trained_hashes=hashes,motion=motion,clearance=evaluate(paths,names,contrasts)),indent=2,allow_nan=False))
    tmp.replace(target)
if __name__=='__main__':
    while not target.exists():
        try:
            review()
        except (subprocess.SubprocessError,BadZipFile,EOFError,json.JSONDecodeError) as e:
            print(e,flush=True)
        if not target.exists():
            time.sleep(50)
