"""Recompute where each frozen PPO rollout failed and check clearance for the scan contrast."""
from pathlib import Path
import json
import subprocess
import sys
import time

folder=Path(__file__).resolve().parent
root=folder.parents[1]
sys.path.insert(0,str(root))
from pad_clearance_compare import evaluate
from pad_motion_pairs import compare
from palm_mesh_review import analyze
from cycle_loss_intervals import audit

source=folder.parent/'第十五轮'
remote='simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand'
arms=['ppo_0_warp_1_scan','ppo_20_warp_1_scan']
paths=[]
for seed in (192867,845273):
    stem=f'fusion_padppo15_{seed}'
    path=source/(stem+'.json')
    paths.append(path)
    while not path.exists():
        time.sleep(35)
    poses=path.with_name(stem+'_successful_poses.npz')
    loss=path.with_name(stem+'_first_loss.json')
    while not (poses.exists() and loss.exists()):
        try:
            cmd=(f'source /tmp/lc_gmh15/environment.sh && cd ~/{remote} && '
                 f'python palm_success_poses.py run/{stem}.json --conditions {" ".join(arms)} && '
                 f'OPENBLAS_NUM_THREADS=1 python bus_first_loss.py run/{stem}.json')
            subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','3090',cmd],check=True,timeout=300)
            subprocess.run(['rsync','-a','-e','ssh -o ConnectTimeout=8','--include='+poses.name,
                            '--include='+loss.name,'--exclude=*',f'3090:{remote}/run/',str(source)+'/'],check=True,timeout=180)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
            print(exc,flush=True)
            time.sleep(40)
    mesh=poses.with_name(poses.stem+'_clearance.json')
    if not mesh.exists():
        analyze(poses)

for name,result in [('PPO逐指采样避掌',evaluate(paths,arms,[arms])),('PPO逐指采样顺滑度',compare(paths,arms)),('PPO一分钟首次失利',audit(paths))]:
    (folder/(name+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
