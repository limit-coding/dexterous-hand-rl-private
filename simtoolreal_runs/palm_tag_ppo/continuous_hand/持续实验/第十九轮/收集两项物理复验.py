from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
import numpy as np
folder=Path(__file__).resolve().parent
root=folder.parents[1]
sys.path.insert(0,str(root))
from palm_mesh_review import analyze
from pool_constrained_trials import pool
from pad_clearance_compare import evaluate
from pad_risk_results import summarize as pairs
from constrained_stroke_results import analyze as check_report

a='a800:/fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/run/'
b='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
def pull(patterns,remote):
    subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',*['--include='+s for s in patterns],
                    '--exclude=*',remote,str(folder)+'/'],timeout=240,check=True)
def write(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False));tmp.replace(path)
while True:
    try:
        pull(['fusion_surface19*.json','fusion_surface19*_successful_poses.npz'],b)
        pull(['fusion_ring19*.json'],a)
        surface=[folder/f'fusion_surface19_{x}.json' for x in 'AB']
        for path in surface:
            if path.exists():
                check_report(json.loads(path.read_text()),np.random.default_rng(834151))
            z=path.with_name(path.stem+'_successful_poses.npz')
            if z.exists() and not z.with_name(z.stem+'_clearance.json').exists():
                analyze(z)
        if all(p.with_name(p.stem+'_successful_poses_clearance.json').exists() for p in surface):
            names=[r['condition'] for r in json.loads(surface[0].read_text())['rows']]
            write(folder/'掌面材料与时延两批.json',pool(surface,[587241,369852]))
            write(folder/'掌面材料与时延避掌.json',evaluate(surface,names,[(names[i],names[j]) for i,j in [(0,1),(2,3),(0,2),(1,3)]]))
        ring=[folder/f'fusion_ring19_{x}.json' for x in 'AB']
        if all(p.exists() for p in ring):
            ds=[json.loads(p.read_text()) for p in ring]
            assert all(r['risk_sha256']==hashlib.sha256((folder/'无穿入起点预警模型.json').read_bytes()).hexdigest() for r in ds)
            assert all(r['warning_time_s']==.80 for r in ds)
            result=pairs(ring)
            for r in ds:
                changed=np.array(r['accepted_changed_packets'])
                treat=(np.array(r['action'])==1)&r['warning']
                assert not changed[~treat].any() and (changed[treat]>0).any()
            result['flagged_assigned']=[int(((np.array(r['action'])==1)&r['warning']).sum()) for r in ds]
            result['at_least_one_changed_packet']=[int((np.array(r['accepted_changed_packets'])>0).sum()) for r in ds]
            write(folder/'报警后换指两批.json',result)
        if (folder/'掌面材料与时延避掌.json').exists() and (folder/'报警后换指两批.json').exists():
            break
    except (subprocess.CalledProcessError,subprocess.TimeoutExpired,json.JSONDecodeError) as exc:
        print(exc,flush=True)
    time.sleep(50)
