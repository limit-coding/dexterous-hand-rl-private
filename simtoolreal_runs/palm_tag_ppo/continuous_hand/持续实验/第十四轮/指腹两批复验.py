"""Audit two independent quantized-pad simulations and time-align their median videos."""
from pathlib import Path
import json
import subprocess
import sys
import time
import numpy as np

folder=Path(__file__).resolve().parent
root=folder.parents[1]
sys.path.insert(0,str(root))
from pad_source_audit import audit
from pad_contact_review import geometry
from material_results import compare

sources=[]
for seed,label in [(418357,'量化指腹60秒'),(763419,'量化指腹60秒第二批')]:
    work=folder/label
    work.mkdir(exist_ok=True)
    stem=f'fusion_padmodel14_1_{seed}'
    while True:
        try:
            subprocess.run(['rsync','-a','-e','ssh -o ConnectTimeout=8 -o BatchMode=yes','--include='+stem+'_video.*','--exclude=*',
                            '3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(work)+'/'],check=True,timeout=90)
            clip=work/(stem+'_video.npz')
            if clip.exists() and clip.with_suffix('.json').exists():
                break
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
            print(exc,flush=True)
        time.sleep(30)
    sources.append(clip)
    if label.endswith('第二批'):
        subprocess.run([sys.executable,str(root/'pad_video_review.py'),str(clip)],check=True)
results=[audit(p,geometry()) for p in sources]
(folder/'两批代表轨迹指腹来源.json').write_text(json.dumps(results,indent=2))
while not (folder/'fusion_padmodel14_1_pooled.json').exists():
    time.sleep(15)
pooled=json.loads((folder/'fusion_padmodel14_1_pooled.json').read_text())
rows=[]
for r in pooled['rows']:
    totals=np.zeros(4,int)
    for s in pooled['seeds']:
        trial=json.loads((folder/f'fusion_padmodel14_1_{s}.json').read_text())
        arm=next(v for v in trial['rows'] if v['condition']==r['condition'])
        totals+=np.array(arm['live_force_samples'])
    rows.append(dict(condition=r['condition'],n=pooled['n'],passed=r['passed'],dropped=r['dropped'],
                     live_finger_samples=int(totals[0]),active_distal=int(totals[1]),active_pad=int(totals[2]),
                     active_distal_but_pad_below_threshold=int(totals[3]),fraction=float(totals[3]/totals[1])))
(folder/'两批指腹读数和通过率.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
