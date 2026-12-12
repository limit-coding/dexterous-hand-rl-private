"""Collect completed runs, verify each cohort and pool the independent pad tests."""
import json
from pathlib import Path
import subprocess
import sys
import time

folder = Path(__file__).resolve().parent
root = folder.parents[1]
sys.path.insert(0,str(root))
import numpy as np
from constrained_stroke_results import analyze
from pool_constrained_trials import pool
from endurance_cycle_pairs import paired

def save(name, result):
    target=folder/name
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(target)


def collect():
    subprocess.run(['rsync','-a','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',
                    '--include=fusion_scanpad15*.json','--include=fusion_padend15*.json','--include=fusion_padsupport15*.json',
                    '--exclude=*','3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',
                    str(folder)+'/'],check=True,timeout=90)
    for prefix,seeds,n in [('fusion_scanpad15',[684152,927465],144),
                           ('fusion_padsupport15',[926381,481376],160)]:
        paths=[folder/f'{prefix}_{s}.json' for s in seeds]
        for path in paths:
            out=path.stem+'_paired.json'
            if path.exists() and not (folder/out).exists():
                value=json.loads(path.read_text())
                assert value['steps']==3000 and value['n']==n
                save(out,analyze(value,np.random.default_rng(value['seed'])))
        out=f'{prefix}_pooled.json'
        if all(p.exists() for p in paths) and not (folder/out).exists():
            save(out,pool(paths,seeds))
    for p in folder.glob('fusion_padend15_*s.json'):
        if p.stem.rsplit('_',1)[-1] not in ('60s','120s','180s'):
            continue
        out=p.stem+'_pairs.json'
        if not (folder/out).exists():
            save(out,paired(p))
    return (folder/'fusion_padsupport15_pooled.json').exists() and (folder/'fusion_padend15_wideB_180s_pairs.json').exists()


if __name__=='__main__':
    while True:
        try:
            if collect() or '--watch' not in sys.argv:
                break
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError,json.JSONDecodeError) as exc:
            if '--watch' not in sys.argv:
                raise
            print(exc,flush=True)
        time.sleep(55)
