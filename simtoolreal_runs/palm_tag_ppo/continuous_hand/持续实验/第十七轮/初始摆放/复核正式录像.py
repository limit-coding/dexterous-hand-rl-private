from pathlib import Path
import json
import shutil
import subprocess
import sys
import time
f=Path(__file__).resolve().parents[1]
root=f.parents[1]
remote='a800:/fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/run/'
for seed in (536819,918643):
    stem=f'fusion_freestart17_{seed}'
    source=f/(stem+'.json')
    out=f/('无穿入60秒_'+str(seed))
    while not source.exists():
        time.sleep(50)
    d=json.loads(source.read_text())
    row=d['rows'][1]
    assert row['condition']=='free_3' and row['shift_mm']==[-1.2,8.3,6.8]
    if not any(row['passed']):
        continue
    out.mkdir(exist_ok=True)
    archive=out/(stem+'_video.npz')
    while True:
        try:
            subprocess.run(['rsync','-a','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',
                            '--include='+stem+'_video.*','--exclude=*',remote,str(out)+'/'],check=True,timeout=120)
            if archive.exists() and archive.with_suffix('.json').exists():
                break
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
            print(exc,flush=True)
        time.sleep(40)
    stats=json.loads(archive.with_suffix('.json').read_text())
    assert row['passed'][stats['original_trial']]
    for program in ('pad_video_review.py','replay.py'):
        subprocess.run([sys.executable,str(root/program),str(archive)],check=True)
    subprocess.run(['ffmpeg','-v','error','-i',str(out/'连续拨动60秒.mp4'),'-f','null','-'],check=True)
