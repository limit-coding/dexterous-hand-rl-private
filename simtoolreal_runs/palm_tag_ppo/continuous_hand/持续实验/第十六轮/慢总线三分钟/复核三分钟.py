"""Summarize each verified minute, then compare on full-mesh clearance over 9,000 frames."""
import json
from pathlib import Path
import subprocess
import sys
import time

folder=Path(__file__).resolve().parent
root=folder.parents[2]
sys.path.insert(0,str(root))
from endurance_progress import summarize
from pool_cycle_endurance import pool
from pad_clearance_compare import evaluate
from palm_mesh_review import analyze

remote='simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand'
arms=['ppo_0_warp_1_scan','ppo_20_warp_1_scan']
cohorts=['tightA','wideA','tightB','wideB']
def save(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)
def pull(pattern):
    subprocess.run(['rsync','-a','-e','ssh -o BatchMode=yes -o ConnectTimeout=8','--include='+pattern,
                    '--exclude=*',f'3090:{remote}/run/',str(folder)+'/'],check=True,timeout=240)

while True:
    try:
        pull('fusion_scanend16_*.json')
        for cohort in cohorts:
            stem='fusion_scanend16_'+cohort
            for second in [60,120,180]:
                check=folder/f'{stem}_{second}s.json'
                stats=folder/f'{stem}_{second}s_summary.json'
                if check.exists() and not stats.exists():
                    save(stats,summarize(json.loads(check.read_text())))
            report=folder/(stem+'.json')
            poses=folder/(stem+'_successful_poses.npz')
            mesh=poses.with_name(poses.stem+'_clearance.json')
            if report.exists() and not poses.exists():
                subprocess.run(['ssh','-o','ConnectTimeout=8','3090',
                                f'source /tmp/lc_gmh15/environment.sh && cd ~/{remote} && '
                                f'python scanend16_src/palm_success_poses.py run/{stem}.json --conditions {" ".join(arms)}'],
                               check=True,timeout=240)
                pull(poses.name)
            if poses.exists() and not mesh.exists():
                analyze(poses)
        for kind in ('tight','wide'):
            base=[folder/f'fusion_scanend16_{kind}{label}' for label in 'AB']
            reports=[p.with_suffix('.json') for p in base]
            final=[p.with_name(p.name+'_180s.json') for p in base]
            if all(p.exists() for p in final) and not (folder/(kind+'_pooled.json')).exists():
                save(folder/(kind+'_pooled.json'),pool(final))
            if all(p.with_name(p.name+'_successful_poses_clearance.json').exists() for p in base):
                save(folder/(kind+'_clear.json'),evaluate(reports,arms,[arms],steps=9000))
        if all((folder/(kind+'_clear.json')).exists() for kind in ('tight','wide')):
            break
    except (subprocess.CalledProcessError,subprocess.TimeoutExpired,json.JSONDecodeError) as exc:
        print(exc,flush=True)
    time.sleep(50)
