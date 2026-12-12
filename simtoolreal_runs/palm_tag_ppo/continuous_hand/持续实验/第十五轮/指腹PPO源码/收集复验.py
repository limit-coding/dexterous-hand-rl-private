import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

folder=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(folder.parents[1]))
from constrained_stroke_results import analyze
from pool_constrained_trials import pool
seeds=[192867,845273]
paths=[folder/f'fusion_padppo15_{seed}.json' for seed in seeds]
while True:
    try:
        subprocess.run(['rsync','-a','-e','ssh -o BatchMode=yes -o ConnectTimeout=8','--include=fusion_padppo15*.json',
                        '--exclude=*','3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(folder)+'/'],timeout=90,check=True)
        for p,seed in zip(paths,seeds):
            if p.exists():
                target=p.with_name(p.stem+'_paired.json')
                if not target.exists():
                    d=json.loads(p.read_text())
                    assert d['n']==144 and d['seed']==seed
                    target.write_text(json.dumps(analyze(d,np.random.default_rng(seed)),indent=2,allow_nan=False))
        if all(p.exists() for p in paths):
            (folder/'fusion_padppo15_pooled.json').write_text(json.dumps(pool(paths,seeds),indent=2,allow_nan=False))
            break
    except (subprocess.CalledProcessError,subprocess.TimeoutExpired,json.JSONDecodeError) as ex:
        print(ex,flush=True)
    time.sleep(55)
