import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from pool_constrained_trials import pool
from constrained_stroke_results import analyze

dest='a800:/fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/run/'
groups=[('fusion_incoming11',[832569,357194],folder.parent/'第十一轮'),
        ('fusion_entryblend13',[195274,894136],folder.parent/'第十三轮'),
        ('fusion_matchedcycle14',[],folder)]
while True:
    try:
        for prefix,seeds,outdir in groups:
            subprocess.run(['rsync','-a','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',
                            '--include='+prefix+'*.json','--exclude=*',dest,str(outdir)+'/'],
                           timeout=90,check=True)
            if seeds:
                files=[outdir/f'{prefix}_{s}.json' for s in seeds]
                for seed,p in zip(seeds,files):
                    out=p.with_name(p.stem+'_paired.json')
                    if p.exists() and not out.exists():
                        r=json.loads(p.read_text())
                        assert r['seed']==seed and r['steps']==3000
                        out.write_text(json.dumps(analyze(r,np.random.default_rng(seed)),indent=2,allow_nan=False))
                pooled=outdir/(prefix+'_pooled.json')
                if all(p.exists() for p in files) and not pooled.exists():
                    pooled.write_text(json.dumps(pool(files,seeds),indent=2,allow_nan=False))
        if all((outdir/(prefix+'_pooled.json')).exists() for prefix,seeds,outdir in groups if seeds) and (folder/'fusion_matchedcycle14_983257_audit.json').exists():
            break
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError,json.JSONDecodeError) as exc:
        print(exc,flush=True)
    time.sleep(55)
