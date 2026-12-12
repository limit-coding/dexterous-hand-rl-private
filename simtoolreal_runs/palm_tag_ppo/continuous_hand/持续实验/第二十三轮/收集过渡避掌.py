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
from pad_clearance_compare import evaluate
from palm_mesh_review import analyze

remote='a800:/fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/run/'
seeds=[243817,984165]
paths=[folder/f'fusion_guard23_{s}.json' for s in seeds]


def save(name,obj):
    p=folder/name
    t=p.with_suffix('.partial')
    t.write_text(json.dumps(obj,indent=2,allow_nan=False))
    t.replace(p)


def changed_after_start(p):
    report=json.loads(p.read_text())
    geom=json.loads(p.with_name(p.stem+'_successful_poses_clearance.json').read_text())
    first=np.array(geom['first_near_tick'])
    stats=[]
    for arm in report['rows']:
        mask=np.asarray(geom['arms'])==arm['condition']
        count=first[mask]
        assert mask.sum()==sum(arm['passed'])
        stats.append(dict(condition=arm['condition'],tested=report['n'],passed=len(count),
                          first_close_by_4p2s=int(((count>0)&(count<=210)).sum()),
                          first_close_4p2_to_10s=int(((count>210)&(count<=500)).sum()),
                          first_close_after_10s=int((count>500).sum()),strict_and_clear=int((count<0).sum())))
    return stats


def review():
    subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=9',
                    '--include=fusion_guard23*.json','--include=fusion_guard23*_successful_poses.npz',
                    '--include=fusion_guard23*_iter*.pt','--include=fusion_late21_continued_iter04.pt',
                    '--include=fusion_late21_continued_iter08.pt','--exclude=*',remote,str(folder)+'/'],
                   check=True,timeout=200)
    for p in paths:
        arc=p.with_name(p.stem+'_successful_poses.npz')
        if arc.exists() and p.exists() and not arc.with_name(arc.stem+'_clearance.json').exists():
            analyze(arc)
    if not all(p.exists() for p in paths):
        return
    reports=[json.loads(p.read_text()) for p in paths]
    assert reports[0]['model_files']==reports[1]['model_files']
    for i,m in enumerate(reports[0]['model_files']):
        weight=(folder if i else folder.parent/'第十八轮')/m['file']
        assert hashlib.sha256(weight.read_bytes()).hexdigest()==m['sha256']
        if i:
            label=['reference','continued','guard'][i]
            selection=json.loads((folder/f'fusion_guard23_{label}_select.json').read_text())
            assert selection['seed']==516842 and selection['seed'] not in seeds
            chosen=max(selection['ranking'][1:],key=lambda r:r['score'])
            assert m['iteration']==chosen['iteration']
    summary=pool(paths,seeds)
    save('过渡避掌持续拨动两批.json',summary)
    if all(p.with_name(p.stem+'_successful_poses_clearance.json').exists() for p in paths):
        names=[r['condition'] for r in summary['rows']]
        result=evaluate(paths,names,[(r['left'],r['right']) for r in summary['contrasts']])
        result['first_near_by_seed']=[changed_after_start(p) for p in paths]
        save('过渡避掌主结果两批.json',result)

while not (folder/'过渡避掌主结果两批.json').exists():
    try:
        review()
    except (subprocess.SubprocessError,BadZipFile,EOFError,json.JSONDecodeError) as exc:
        print(exc,flush=True)
    time.sleep(55)
