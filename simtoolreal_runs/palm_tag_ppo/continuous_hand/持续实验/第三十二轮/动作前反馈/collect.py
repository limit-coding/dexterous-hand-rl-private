import os
from pathlib import Path
import subprocess
import sys
import time
here=Path(__file__).resolve().parent
out=here.parent
target=out/'动作前反馈预测回摆两批.json'
while not target.exists():
    try:
        subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=12',
            '--include=fusion_sense32*.json','--include=fusion_sense32*_pairs.npz','--include=fusion_sense32*_initial.npz',
            '--exclude=*','3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(out)+'/'],check=True,timeout=220)
    except subprocess.SubprocessError as exc:
        print(exc,flush=True)
    if all((out/('fusion_sense32_'+lab+suffix)).exists() for lab in ('fit','A','B') for suffix in ('.json','_pairs.npz','_initial.npz')):
        subprocess.run([sys.executable,str(here/'predict.py')],env=dict(os.environ,OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1'),check=True)
    if not target.exists():time.sleep(30)
