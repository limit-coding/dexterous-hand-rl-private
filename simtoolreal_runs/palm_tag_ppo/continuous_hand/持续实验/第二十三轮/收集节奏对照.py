import json
from pathlib import Path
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

remote='simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand'
seeds=[591826,324785]
stems=['fusion_rate23_'+k for k in 'AB']
paths=[folder/(s+'.json') for s in stems]


def save(name,obj):
    p=folder/name
    t=p.with_suffix('.partial')
    t.write_text(json.dumps(obj,indent=2,allow_nan=False))
    t.replace(p)


def update():
    for stem in stems:
        if (folder/(stem+'_gates.json')).exists() and not (folder/(stem+'_late.json')).exists():
            command=(f'cd ~/{remote} && source surface19_src/env.sh && '
                     f'(test -s run/{stem}_late.json || python rate23_src/late.py run/{stem}.json)')
            subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','3090',command],check=True,timeout=180)
    subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',
                    '--include=fusion_rate23*.json','--include=fusion_rate23*_successful_poses.npz','--exclude=*',
                    '3090:'+remote+'/run/',str(folder)+'/'],check=True,timeout=240)
    for path in paths:
        z=path.with_name(path.stem+'_successful_poses.npz')
        if z.exists() and not z.with_name(z.stem+'_clearance.json').exists():
            analyze(z)
    if not all(p.with_name(p.stem+'_late.json').exists() for p in paths):
        return
    data=pool(paths,seeds)
    more=[json.loads((folder/(stem+'_late.json')).read_text()) for stem in stems]
    assert [r['seed'] for r in more]==seeds
    rng=np.random.default_rng(681943)
    for i,row in enumerate(data['rows']):
        rs=[r['rows'][i] for r in more]
        assert all(r['condition']==row['condition'] for r in rs)
        for key in ('first12_qualified','qualified_late48'):
            row[key]=sum(sum(r[key]) for r in rs)
    names=[r['condition'] for r in data['rows']]
    pairs=[(c['left'],c['right']) for c in data['contrasts']]
    for c,(a,b) in zip(data['contrasts'],pairs):
        for key in ('first12_qualified','qualified_late48'):
            diffs=[np.subtract(r['rows'][names.index(b)][key],r['rows'][names.index(a)][key],dtype=int) for r in more]
            draws=np.mean([rng.choice(d,(10000,len(d))).mean(1) for d in diffs],axis=0)
            c[key]=dict(difference_pp=float(100*np.mean(diffs)),ci_pp=(100*np.quantile(draws,[.025,.975])).tolist())
    save('后段节奏两批.json',data)
    if all(p.with_name(p.stem+'_successful_poses_clearance.json').exists() for p in paths):
        save('后段节奏避掌两批.json',evaluate(paths,names,pairs))


if __name__=='__main__':
    while not (folder/'后段节奏避掌两批.json').exists():
        try:
            update()
        except (subprocess.SubprocessError,BadZipFile,EOFError,json.JSONDecodeError) as exc:
            print(exc,flush=True)
        time.sleep(45)
