from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
from zipfile import BadZipFile

import numpy as np
folder=Path(__file__).resolve().parent
root=folder.parents[1]
sys.path.insert(0,str(root))
from pool_constrained_trials import pool
from palm_mesh_review import analyze
from pad_clearance_compare import evaluate
remote='a800:/fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/run/'
seeds=[418237,759164]
paths=[folder/f'fusion_late21_{s}.json' for s in seeds]
warm=folder.parent/'第十八轮/fusion_spawnppo18_iter12.pt'


def save(name, obj):
    p=folder/name
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); tmp.replace(p)


def review():
    subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=10',
                    '--include=fusion_late21*.json','--include=fusion_late21*_successful_poses.npz',
                    '--include=fusion_late21*_iter*.pt','--exclude=*',remote,str(folder)+'/'],
                   check=True,timeout=220)
    for path in paths:
        arc=path.with_name(path.stem+'_successful_poses.npz')
        if arc.exists() and not arc.with_name(arc.stem+'_clearance.json').exists():
            analyze(arc)
    if not all(p.exists() for p in paths):
        return
    rs=[json.loads(p.read_text()) for p in paths]
    assert rs[0]['model_files']==rs[1]['model_files']
    for i, m in enumerate(rs[0]['model_files']):
        path=folder/m['file'] if i else warm
        assert hashlib.sha256(path.read_bytes()).hexdigest()==m['sha256']
    summary=pool(paths,seeds)
    for c in summary['contrasts']:
        for tick in (210,600):
            counts=np.zeros(2,int)
            for r in rs:
                for i,key in enumerate(('left','right')):
                    row=next(a for a in r['rows'] if a['condition']==c[key])
                    end=np.array(row['first_drop_tick'])
                    counts[i]+=((end>0)&(end<=tick)).sum()
            c['drops_by_tick_'+str(tick)] = counts.tolist()
    save('连续性微调两批.json',summary)
    if all(p.with_name(p.stem+'_successful_poses_clearance.json').exists() for p in paths):
        names=[r['condition'] for r in rs[0]['rows']]
        save('连续性微调全程避掌.json',evaluate(paths,names,[(c['left'],c['right']) for c in summary['contrasts']]))


if __name__=='__main__':
    while not (folder/'连续性微调全程避掌.json').exists():
        try:
            review()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as exc:
            print(exc,flush=True)
        time.sleep(55)
