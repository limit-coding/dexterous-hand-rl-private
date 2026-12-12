"""Collect paired 60 s control trials and verify sensor provenance, training chain and initial states."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
from zipfile import BadZipFile

import numpy as np

folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from pad_clearance_compare import evaluate
from palm_mesh_review import analyze
from pool_constrained_trials import pool

prefix='fusion_vectorppo25'
seeds=(912754,387195)
variants=('magnitude','direction')
paths=[folder/f'{prefix}_{s}.json' for s in seeds]
remote='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
reference=folder.parent/'第十八轮/fusion_spawnppo18_iter12.pt'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(name,data):
    p=folder/name
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(p)


def check_all(reports):
    assert len({728165,451982,*seeds,*[615294+i*149 for i in range(1,5)]})==8
    previous={b:reference for b in variants}
    for i in range(1,5):
        for branch in variants:
            record=json.loads((folder/f'{prefix}_{branch}_train_{i}.json').read_text())
            assert (record['seed'],record['n'],record['steps'])==(615294+i*149,64,1000)
            assert record['branch']==branch and record['training']['valid_decisions']>0
            assert record['model_files'][0]['sha256']==sha(previous[branch])
            assert record['policy_input_size']==52 and record['vector_magnitude_max_error']<2.e-5
            assert (record['direction_weights_max_abs']>0)==(branch=='direction')
            previous[branch]=folder/f'{prefix}_{branch}_iter{i:02d}.pt'
    assert reports[0]['model_files']==reports[1]['model_files']
    weights=[reference,*previous.values()]
    for model,path in zip(reports[0]['model_files'],weights,strict=True):
        assert model['file']==path.name and model['sha256']==sha(path)
    for report,path,s in zip(reports,paths,seeds,strict=True):
        assert (report['seed'],report['n'],report['steps'])==(s,96,3000)
        assert report['policy_input_size']==52 and report['vector_magnitude_max_error']<2.e-5
        assert report['signed_components_peak']>0 and report['input_calls']==1782
        for row in report['rows']:
            assert row['direction_supplied']==row['condition'].endswith('_direction')
        with np.load(path.with_name(path.stem+'_initial.npz')) as z:
            assert int(z['seed'])==s
            for k in ['pose','joints']:
                a=z[k]
                assert a.shape[:2]==(9,96)
                np.testing.assert_array_equal(a,np.broadcast_to(a[0],a.shape))
            assert np.abs(z['jitter_m']).max()<=.0005


def audit():
    subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',
        *['--include='+prefix+pat for pat in ('*.json','*_iter*.pt','*_initial.npz','*_successful_poses.npz')],
        '--exclude=*',remote,str(folder)+'/'],check=True,timeout=240)
    for path in paths:
        arc=path.with_name(path.stem+'_successful_poses.npz')
        if arc.exists() and not arc.with_name(arc.stem+'_clearance.json').exists():
            analyze(arc)
    if not all(p.exists() for p in paths):
        return
    reports=[json.loads(p.read_text()) for p in paths]
    check_all(reports)
    summary=pool(paths,seeds)
    summary.update(models=reports[0]['model_files'],primary=['pad50_magnitude','pad50_direction'])
    save('三轴控制两批.json',summary)
    if all(p.with_name(p.stem+'_successful_poses_clearance.json').exists() for p in paths):
        names=[r['condition'] for r in summary['rows']]
        pairs=[(r['left'],r['right']) for r in summary['contrasts']]
        save('三轴控制避掌两批.json',evaluate(paths,names,pairs))


if __name__=='__main__':
    while not (folder/'三轴控制避掌两批.json').exists():
        try:
            audit()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as e:
            print(e,flush=True)
        time.sleep(45)
