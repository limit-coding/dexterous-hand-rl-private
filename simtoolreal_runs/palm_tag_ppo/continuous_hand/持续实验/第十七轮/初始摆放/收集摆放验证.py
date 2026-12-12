import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

folder=Path(__file__).resolve().parents[1]
root=folder.parents[1]
sys.path.insert(0,str(root))
from fixture_reset_mesh import check
from palm_mesh_review import analyze
from pool_constrained_trials import pool
from pad_clearance_compare import evaluate
seeds=[536819,918643]
reports=[folder/f'fusion_freestart17_{s}.json' for s in seeds]
remote='a800:/fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/run/'
design_file=Path(__file__).with_name('无穿入起点.json')
design=json.loads(design_file.read_text())['rows']
digest=hashlib.sha256(design_file.read_bytes()).hexdigest()

def write(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)

while True:
    try:
        subprocess.run(['rsync','-a','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',
                        '--include=fusion_freestart17*.json','--include=fusion_freestart17*_initial.npz',
                        '--include=fusion_freestart17*_successful_poses.npz','--exclude=*',remote,str(folder)+'/'],
                       timeout=240,check=True)
        for p in folder.glob('fusion_freestart17*_initial.npz'):
            result=p.with_name(p.stem+'_mesh.json')
            if not result.exists():
                data=check(p)
                for row in data['rows'][1:]:
                    setting=next(x for x in design if x['shift_mm']==row['shift_mm'])
                    assert row['minimum_mm']>=setting['lower_bound_for_half_mm_box_mm']-.001
                write(result,data)
        for p in reports:
            poses=p.with_name(p.stem+'_successful_poses.npz')
            if poses.exists() and not poses.with_name(poses.stem+'_clearance.json').exists():
                analyze(poses)
        if all(p.with_name(p.stem+'_successful_poses_clearance.json').exists() for p in reports):
            ds=[json.loads(p.read_text()) for p in reports]
            assert all(d['fixture_sha256']==digest and d['n']==192 for d in ds)
            names=[r['condition'] for r in ds[0]['rows']]
            write(folder/'无穿入起点两批旋转.json',pool(reports,seeds))
            write(folder/'无穿入起点两批避掌.json',evaluate(reports,names,[names]))
            break
    except (subprocess.CalledProcessError,subprocess.TimeoutExpired,json.JSONDecodeError) as exc:
        print(exc,flush=True)
    time.sleep(55)
