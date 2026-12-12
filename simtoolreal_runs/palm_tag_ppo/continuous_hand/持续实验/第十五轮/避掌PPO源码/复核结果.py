import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
folder=Path(__file__).resolve().parents[1]
root=folder.parents[1]
sys.path.insert(0,str(root))
from material_results import compare

seeds=[714592,965328]
dest='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
for seed in seeds:
    name=f'fusion_clearppo15_{seed}'
    src=folder/(name+'.json')
    while True:
        try:
            subprocess.run(['rsync','-a','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',
                            '--include=fusion_clearppo15*.json','--include=fusion_clearppo15_iter*.pt',
                            '--exclude=*',dest,str(folder)+'/'],timeout=90,check=True)
            if src.exists():
                break
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
            print(exc,flush=True)
        time.sleep(55)
    trial=json.loads(src.read_text())
    assert trial['seed']==seed and trial['n']==160 and trial['steps']==3000
    rows=trial['rows']
    assert rows[0]['iteration']==rows[1]['iteration']==0 and rows[2]['iteration']==rows[3]['iteration']>0
    names=[r['condition'] for r in rows]
    subprocess.run(['ssh','3090','source /tmp/lc_gmh15/environment.sh && cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand && python palm_success_poses.py run/'+name+'.json --conditions '+' '.join(names)],check=True)
    archive=name+'_successful_poses.npz'
    subprocess.run(['rsync','-a',dest+archive,str(folder)+'/'],check=True,timeout=300)
    subprocess.run([sys.executable,str(root/'palm_mesh_review.py'),str(folder/archive)],check=True)
    data=json.loads((folder/(name+'_successful_poses_clearance.json')).read_text())
    checks=[]
    arms=np.array(data['arms'])
    for r in rows:
        seen=arms==r['condition']
        idx=np.asarray(data['trials'],int)[seen]
        good=np.array(r['passed'])
        np.testing.assert_array_equal(good,~(np.array(r['invalid'])|r['drops'])&(np.array(r['turns'])>=6)&(np.array(r['min2'])>=15)&(np.array(r['last10'])>=1))
        np.testing.assert_array_equal(np.sort(idx),np.flatnonzero(good))
        exact=np.zeros(len(good),bool)
        exact[idx]=np.array(data['minimum_mm'])[seen]>1
        certified=np.array(r['certified'])
        assert np.all(~certified|exact)
        checks.append(dict(name=r['condition'],pass60=good.tolist(),clear=exact.tolist(),drop=r['drops']))
    (folder/(name+'_exact.json')).write_text(json.dumps(checks))
records=[json.loads((folder/f'fusion_clearppo15_{s}_exact.json').read_text()) for s in seeds]
rng=np.random.default_rng(892061)
pairs=[]
for i in (0,1):
    for metric in ('pass60','clear','drop'):
        ds=[np.asarray(r[i+2][metric],int)-np.asarray(r[i][metric],int) for r in records]
        boot=np.mean([rng.choice(d,(12000,len(d))).mean(1) for d in ds],axis=0)
        pairs.append(dict(schedule=('sync','scan')[i],metric=metric,base=sum(sum(r[i][metric]) for r in records),
                          updated=sum(sum(r[i+2][metric]) for r in records),n=sum(map(len,ds)),
                          difference_pp=float(100*np.concatenate(ds).mean()),ci_pp=(100*np.quantile(boot,[.025,.975])).tolist()))
(folder/'避掌PPO两批实测间隙.json').write_text(json.dumps(pairs,indent=2,allow_nan=False))
