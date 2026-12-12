"""Verify the hard-start endpoint and render a physically separated long-run recording."""
import json
from pathlib import Path
import subprocess
import sys
import time
folder=Path(__file__).resolve().parent
root=folder.parents[2]
sys.path.insert(0,str(root))
from fixture_reset_mesh import check
from palm_mesh_review import analyze
from pool_cycle_endurance import pool
from pad_clearance_compare import evaluate
from endurance_progress import summarize
remote='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
def write(path,doc):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc,indent=2,allow_nan=False))
    tmp.replace(path)
def sync(patterns):
    cmd=['rsync','-a','-e','ssh -o BatchMode=yes -o ConnectTimeout=8']
    cmd += ['--include='+x for x in patterns]
    subprocess.run(cmd+['--exclude=*',remote,str(folder)+'/'],check=True,timeout=240)

for label in ('A','B'):
    stem='fusion_freeend17_'+label
    base=folder/stem
    src=base.with_suffix('.json')
    poses=folder/(stem+'_successful_poses.npz')
    replay=folder/(stem+'_successful_replay.npz')
    initial=folder/(stem+'_initial.npz')
    while True:
        try:
            sync([stem+'*.json',poses.name,replay.name,initial.name])
            for second in (60,120,180):
                track=folder/f'{stem}_{second}s.json'
                out=track.with_name(track.stem+'_summary.json')
                if track.exists() and not out.exists():
                    write(out,summarize(json.loads(track.read_text())))
            if initial.exists() and not initial.with_suffix('.mesh.json').exists():
                m=check(initial)
                assert m['rows'][1]['minimum_mm']>0
                write(initial.with_suffix('.mesh.json'),m)
            if src.exists() and poses.exists():
                r=json.loads(src.read_text())
                assert r['n']==128 and r['steps']==9000
                row=next(v for v in r['rows'] if v['condition']=='free_3')
                if not any(row['passed']) or replay.exists():
                    break
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError,json.JSONDecodeError) as exc:
            print(exc,flush=True)
        time.sleep(55)
    analyze(poses)
    out=folder/('释放后连续拨动_'+label)
    if any(row['passed']):
        analyze(replay)
        subprocess.run([sys.executable,str(folder/'选择避掌样本.py'),str(base),str(out)],check=True)
        if (out/'避掌轨迹.npz').exists():
            subprocess.run([sys.executable,str(root/'replay.py'),str(out/'避掌轨迹.npz')],check=True)
            subprocess.run(['ffmpeg','-v','error','-i',str(out/'连续拨动180秒.mp4'),'-f','null','-'],check=True)
paths=[folder/f'fusion_freeend17_{x}.json' for x in ('A','B')]
names=['nominal','free_3']
write(folder/'两批三分钟通过与掉落.json',pool([p.with_name(p.stem+'_180s.json') for p in paths]))
write(folder/'两批三分钟达标且避掌.json',evaluate(paths,names,[names],steps=9000))
