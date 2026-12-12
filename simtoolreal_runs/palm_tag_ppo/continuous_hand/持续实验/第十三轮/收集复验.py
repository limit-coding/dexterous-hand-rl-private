"""Sync completed reports and verify their matched trials without launching GPU work."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

folder=Path(__file__).resolve().parent
root=folder.parents[1]
sys.path.insert(0,str(root))
from constrained_stroke_results import analyze
from pool_constrained_trials import pool
from endurance_progress import summarize
import numpy as np

groups={'fusion_residualppo13':('3090',[492713,857329]),
        'fusion_cyclefriction13':('a800',[387416,519284]),
        'fusion_slowcycle13_regular':('3090',[624813,456298]),
        'fusion_slowcycle13_sdk':('3090',[624813,456298]),
        'fusion_cyclepalm13':('3090',[582463,947152])}
remote={'3090':'simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand',
        'a800':'/fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand'}


def save(name,value):
    path=folder/name
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)


def sync(host):
    patterns=['fusion_cycleend13*.json'] if host=='3090' else []
    for key,(where,_) in groups.items():
        if where==host:
            patterns.append(key+'*.json')
    if host=='3090':
        patterns+=['fusion_residualppo13_iter*.pt']
    args=['rsync','-a','-e','ssh -o BatchMode=yes -o ConnectTimeout=8']
    args.extend('--include='+p for p in patterns)
    subprocess.run(args+['--exclude=*',f'{host}:{remote[host]}/run/',str(folder)+'/'],check=True,timeout=90)


def process(host):
    for prefix,(where,seeds) in groups.items():
        if where!=host:
            continue
        paths=[folder/f'{prefix}_{seed}.json' for seed in seeds]
        for seed,path in zip(seeds,paths):
            out=path.stem+'_paired.json'
            if path.is_file() and not (folder/out).is_file():
                report=json.loads(path.read_text())
                assert report['seed']==seed
                save(out,analyze(report,np.random.default_rng(seed+491)))
        out=prefix+'_pooled.json'
        if all(p.exists() for p in paths) and not (folder/out).is_file():
            save(out,pool(paths,seeds))
    for p in folder.glob('fusion_cycleend13_*s.json'):
        if p.stem.rsplit('_',1)[-1] not in ('60s','120s','180s'):
            continue
        if not (folder/(p.stem+'_verified.json')).exists():
            save(p.stem+'_verified.json',summarize(json.loads(p.read_text())))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('host',choices=list(remote))
    a.add_argument('--watch',action='store_true')
    args=a.parse_args()
    while True:
        try:
            sync(args.host)
            process(args.host)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
            if not args.watch:
                raise
            print(exc,flush=True)
        complete=all((folder/(k+'_pooled.json')).exists() for k,(h,_) in groups.items() if h==args.host)
        complete=complete and (args.host!='3090' or (folder/'fusion_cycleend13_wide_180s_verified.json').exists())
        if not args.watch or complete:
            break
        time.sleep(55)
