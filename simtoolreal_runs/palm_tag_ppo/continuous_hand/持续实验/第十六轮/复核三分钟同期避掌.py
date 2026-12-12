"""Measure both controls on all successful 180 s trials and preserve contact timing."""
from pathlib import Path
import json
import subprocess
import sys
import time

folder=Path(__file__).resolve().parent
root=folder.parents[1]
sys.path.insert(0,str(root))
from palm_mesh_review import analyze
from pad_clearance_compare import evaluate

remote='simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand'
source=folder.parent/'第十五轮'
arms=['cycle_0','cycle_1']
for cohort in ('tightA','wideA','tightB','wideB'):
    stem='fusion_padend15_'+cohort
    report=source/(stem+'.json')
    poses=source/(stem+'_successful_poses.npz')
    while not report.exists():
        time.sleep(35)
    while not poses.exists():
        try:
            subprocess.run(['ssh','-o','ConnectTimeout=8','3090',f'source /tmp/lc_gmh15/environment.sh && cd ~/{remote} && '
                            f'python scanend16_src/palm_success_poses.py run/{stem}.json --conditions cycle_0 cycle_1'],
                           check=True,timeout=240)
            subprocess.run(['rsync','-a','-e','ssh -o ConnectTimeout=8',f'3090:{remote}/run/{poses.name}',str(source)+'/'],
                           check=True,timeout=240)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
            print(exc,flush=True)
            time.sleep(40)
    analyze(poses)
    reports=[report]
    if cohort.endswith('B'):
        reports.insert(0,source/(stem[:-1]+'A.json'))
    stats=evaluate(reports,arms,[arms],steps=9000)
    (source/(stem+'_all_clear_pairs.json')).write_text(json.dumps(stats,indent=2,allow_nan=False))
