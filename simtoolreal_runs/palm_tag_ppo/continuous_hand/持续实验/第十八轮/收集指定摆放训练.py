"""Audit the new and frozen fused controllers on identical, physically realized trials."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from palm_mesh_review import analyze
from pool_constrained_trials import pool
from pad_clearance_compare import evaluate

seeds=[618734,285641]
prefix='fusion_spawnppo18_'
remote='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
paths=[folder/(prefix+str(i)+'.json') for i in seeds]
def write(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False))
    temp.replace(path)
while True:
    try:
        patterns=['*.json','*_successful_poses.npz','iter*.pt','*_probe.npz']
        subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',
                        *['--include='+prefix+i for i in patterns],'--exclude=*',remote,str(folder)+'/'],check=True,timeout=240)
        for p in paths:
            archive=p.with_name(p.stem+'_successful_poses.npz')
            if archive.exists() and not archive.with_name(archive.stem+'_clearance.json').exists():
                analyze(archive)
        if all(p.with_name(p.stem+'_successful_poses_clearance.json').exists() for p in paths):
            ds=[json.loads(p.read_text()) for p in paths]
            ds0=json.loads((folder/'fusion_spawnfixture18_select.json').read_text())
            assert all(d['shift_mm']==[-.6,6.6,5.1] and d['parent_sha256']==ds0['checkpoint_sha256'] for d in ds)
            sha=hashlib.sha256((folder/'fusion_spawnfixture18_select.json').read_bytes()).hexdigest()
            assert all(d['placement_selection_sha256']==sha for d in ds)
            names=[r['condition'] for r in ds[0]['rows']]
            assert names==[r['condition'] for r in ds[1]['rows']] and names[0]=='update_0_sync' and names[1]=='update_0_scan'
            write(folder/'指定摆放训练60秒.json',pool(paths,seeds))
            write(folder/'指定摆放训练60秒避掌.json',evaluate(paths,names,[(names[1],names[3]),(names[0],names[2])]))
            break
    except (subprocess.CalledProcessError,subprocess.TimeoutExpired,json.JSONDecodeError) as exc:
        print(exc,flush=True)
    time.sleep(60)
