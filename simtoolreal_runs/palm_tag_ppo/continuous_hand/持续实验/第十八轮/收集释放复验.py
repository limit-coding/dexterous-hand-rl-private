from zipfile import BadZipFile
"""Freeze the A800 selection for both hosts and recompute geometry outside the simulator."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

folder=Path(__file__).resolve().parent
root=folder.parents[1]
sys.path[:0]=[str(root),str(folder.parent/'第十七轮/初始摆放')]
from fixture_reset_mesh import check
from palm_mesh_review import analyze
from pool_constrained_trials import pool
from pad_clearance_compare import evaluate
from pool_cycle_endurance import pool as endurance_pool

a800='a800:/fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/run/'
second='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
ssh='ssh -o BatchMode=yes -o ConnectTimeout=12'
prefix='fusion_spawnfixture18_'
digest=hashlib.sha256((folder/'释放复验/无穿入起点.json').read_bytes()).hexdigest()
def sync(src,dest,patterns=()):
    filters=['--include='+s for s in patterns]+(['--exclude=*'] if patterns else [])
    subprocess.run(['rsync','-az','-e',ssh,*filters,str(src),str(dest)],timeout=300,check=True)
def save(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False))
    temp.replace(path)
def report(label):
    return folder/(prefix+label+'.json')
def collect():
    patterns=[prefix+'*.json',prefix+'*_initial.npz',prefix+'*_probe.npz',prefix+'*_successful_poses.npz',
              prefix+'*_video.npz']
    sync(a800,str(folder)+'/',patterns)
    selection=report('select')
    if selection.exists():
        first=json.loads(selection.read_text())
        assert first['seed']==476158 and first['fixture_sha256']==digest and len(first['rows'])==4
        if not (folder/'选择文件同步.json').exists():
            sync(selection,second)
            save(folder/'选择文件同步.json',dict(sha256=hashlib.sha256(selection.read_bytes()).hexdigest()))
    sync(second,str(folder)+'/',[prefix+'air_3090*'+e for e in ['.json','_probe.npz']]+
         [p.replace(prefix+'*',prefix+'longB*') for p in patterns])
    for p in folder.glob(prefix+'*_initial.npz'):
        dest=p.with_name(p.stem+'_mesh.json')
        if 'air_' not in p.stem and not dest.exists():
            save(dest,check(p))
    for p in folder.glob(prefix+'*_successful_poses.npz'):
        if not p.with_name(p.stem+'_clearance.json').exists():
            analyze(p)
    for labels,steps,seeds in [(['A','B'],3000,[758246,294671]),(['longA','longB'],9000,[964832,618273])]:
        paths=[report(label) for label in labels]
        if not all(p.exists() for p in paths):
            continue
        rows=[json.loads(p.read_text()) for p in paths]
        assert all(r['fixture_sha256']==digest and r['seed']==s and r['steps']==steps for r,s in zip(rows,seeds))
        assert rows[0]['checkpoint_sha256']==rows[1]['checkpoint_sha256']==first['checkpoint_sha256']
        names=[r['condition'] for r in rows[0]['rows']]
        assert names==[r['condition'] for r in rows[1]['rows']]
        summary=folder/f'{steps//50}秒配对.json'
        if not summary.exists():
            data=pool(paths,seeds) if steps==3000 else endurance_pool([report(s+'_180s') for s in labels])
            save(summary,data)
        clearance=folder/f'{steps//50}秒避掌.json'
        if not clearance.exists() and all(p.with_name(p.stem+'_successful_poses_clearance.json').exists() for p in paths):
            save(clearance,evaluate(paths,names,[names],steps=steps))
while not (folder/'180秒避掌.json').exists() or not (folder/'60秒避掌.json').exists():
    try:
        collect()
    except (subprocess.CalledProcessError,subprocess.TimeoutExpired,json.JSONDecodeError,EOFError,BadZipFile) as exc:
        print(exc,flush=True)
    time.sleep(45)
