"""Collect the matched runs and verify any clearance claim against the full collision geometry."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
folder=Path(__file__).resolve().parents[1]
root=folder.parents[1]
sys.path.insert(0,str(root))
from constrained_stroke_results import analyze as audit_rollout
from pad_clearance_compare import evaluate
from palm_mesh_review import analyze as measure
from pool_constrained_trials import pool

seeds=[864173,397618]
reports=[folder/f'fusion_centerppo17_{s}.json' for s in seeds]
names=[f'{label}_{timing}' for label in ('parent','clearance','center') for timing in ('sync','scan')]
pairs=[(names[i],names[j]) for i,j in [(3,5),(2,4),(1,5),(0,4),(1,3),(0,2)]]
remote='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
def write(p,result):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(p)

while True:
    try:
        subprocess.run(['rsync','-a','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',
                        '--include=fusion_centerppo17*.json','--include=fusion_centerppo17_iter*.pt',
                        '--include=fusion_centerppo17_*_successful_poses.npz','--exclude=*',remote,str(folder)+'/'],
                       timeout=180,check=True)
        for p in reports:
            if not p.exists():
                continue
            data=json.loads(p.read_text())
            assert data['n']==160 and data['steps']==3000 and [r['condition'] for r in data['rows']]==names
            check=p.with_name(p.stem+'_paired.json')
            if not check.exists():
                write(check,audit_rollout(data,np.random.default_rng(data['seed'])))
            archive=p.with_name(p.stem+'_successful_poses.npz')
            geometry=archive.with_name(archive.stem+'_clearance.json')
            if archive.exists() and not geometry.exists():
                measure(archive)
            if geometry.exists():
                g=json.loads(geometry.read_text())
                keys=set(zip(g['arms'],g['trials']))
                exact={k for k,v in zip(zip(g['arms'],g['trials']),g['minimum_mm']) if v>1}
                assert keys=={(r['condition'],i) for r in data['rows'] for i in np.flatnonzero(r['passed'])}
                assert all((r['condition'],i) in exact for r in data['rows'] for i in np.flatnonzero(r['certified']))
        if all(p.with_name(p.stem+'_successful_poses_clearance.json').exists() for p in reports):
            ds=[json.loads(p.read_text()) for p in reports]
            assert ds[0]['sha256']==ds[1]['sha256']
            for name,digest in zip(ds[0]['checkpoint_files'],ds[0]['sha256']):
                paths=list(folder.parent.glob('*/'+name))
                assert any(hashlib.sha256(x.read_bytes()).hexdigest()==digest for x in paths)
            write(folder/'内移训练两批达标与掉落.json',pool(reports,seeds))
            write(folder/'内移训练两批避掌.json',evaluate(reports,names,pairs))
            break
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError,json.JSONDecodeError) as exc:
        print(exc,flush=True)
    time.sleep(50)
