from pathlib import Path
import json
import hashlib
import subprocess
import sys
import time
from zipfile import BadZipFile
import numpy as np
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from palm_mesh_review import analyze
from pad_clearance_compare import evaluate
from pool_constrained_trials import pool

remote='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
seeds=[293851,674192]
paths=[folder/f'fusion_pace27_{label}.json' for label in 'AB']
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,data):
    p=folder/name
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(p)

def review():
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=8 -o BatchMode=yes',
        *['--include=fusion_pace27'+i for i in ['*.json','*_initial.npz','*_successful_poses.npz','*_iter*.pt']],
        '--exclude=*',remote,str(folder)+'/'],check=True,timeout=240)
    for p in paths:
        archive=p.with_name(p.stem+'_successful_poses.npz')
        if archive.exists() and not archive.with_name(archive.stem+'_clearance.json').exists():
            analyze(archive)
    if not all(p.exists() for p in paths):
        return
    ref=folder.parent/'第十八轮/fusion_spawnppo18_iter12.pt'
    weights=[ref]
    for b in ['ordinary','pace']:
        previous=ref
        for i in [1,2,3]:
            t=json.loads((folder/f'fusion_pace27_{b}_train_{i}.json').read_text())
            assert t['n']==96 and t['steps']==3000 and t['seed']==563912+173*i and t['seed'] not in seeds
            assert t['model_files'][0]['sha256']==sha(previous)
            assert t['training']['frozen_decisions']==114 and t['training']['decision_steps']==480
            assert t['training']['valid_decisions']>0 and t['post_landmark_decisions']==480
            assert (max(t['total_bonus_per_start'])>0)==(b=='pace')
            assert t['rows'][0]['pad_mu']==.5 and t['target_long_turns']==[.7,1.]
            previous=folder/f'fusion_pace27_{b}_iter{i:02d}.pt'
        weights.append(previous)
    for p,s in zip(paths,seeds):
        r=json.loads(p.read_text())
        assert r['seed']==s and r['frozen_seconds']==12. and r['full_mix_at']==12.4
        for m,w in zip(r['model_files'],weights,strict=True):
            assert m['file']==w.name and m['sha256']==sha(w)
        with np.load(p.with_name(p.stem+'_initial.npz')) as z:
            assert int(z['seed'])==s and z['pose'].shape==(9,96,7)
            for k in ['pose','joints']:
                v=z[k]
                np.testing.assert_array_equal(v,np.broadcast_to(v[0],v.shape))
    out=pool(paths,seeds)
    out.update(primary=['pad50_ordinary','pad50_pace'],checkpoint_iteration=3)
    save('长程奖励两批.json',out)
    if all(p.with_name(p.stem+'_successful_poses_clearance.json').exists() for p in paths):
        names=[i['condition'] for i in out['rows']]
        pairs=[(i['left'],i['right']) for i in out['contrasts']]
        save('长程奖励避掌两批.json',evaluate(paths,names,pairs))

if __name__=='__main__':
    while not (folder/'长程奖励避掌两批.json').exists():
        try:
            review()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as exc:
            print(exc,flush=True)
        time.sleep(50)
