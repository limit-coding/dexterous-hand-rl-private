from pathlib import Path
import json
import os
import subprocess
import sys
import time

folder=Path(__file__).resolve().parent
root=folder.parents[1]
for label in ('A','longB'):
    stem='fusion_spawnfixture18_'+label
    source=folder/(stem+'.json')
    while not source.exists():
        time.sleep(30)
    d=json.loads(source.read_text())
    row=d['rows'][1]
    assert row['condition']=='free_1' and row['shift_mm']==[-.6,6.6,5.1]
    if not any(row['passed']):
        continue
    out=folder/('新起点连续'+str(d['steps']//50)+'秒')
    out.mkdir(exist_ok=True)
    for suffix in ('_video.npz','_video.json'):
        p=folder/(stem+suffix)
        while not p.exists():
            time.sleep(20)
        target=out/p.name
        if not target.exists():
            target.symlink_to(os.path.relpath(p,out))
    meta=json.loads((out/(stem+'_video.json')).read_text())
    trial=meta['original_trial']
    assert row['passed'][trial] and meta['seed']==d['seed']
    assert meta['results']['free_1']['turns']==[row['turns'][trial]]
    for program in ('pad_video_review.py','replay.py'):
        subprocess.run([sys.executable,str(root/program),str(out/(stem+'_video.npz'))],check=True)
    subprocess.run(['ffmpeg','-v','error','-i',str(out/f"连续拨动{d['steps']//50}秒.mp4"),'-f','null','-'],check=True)
    (out/'视频校验.json').write_text(json.dumps(dict(seconds=d['steps']//50,seed=d['seed'],trial=trial,full_decode=True)))
