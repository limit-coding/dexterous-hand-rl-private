import os
from pathlib import Path
import subprocess
import sys
import time
here=Path(__file__).resolve().parent
out=here.parent
target=out/'按延迟融合独立两批.json'
while not target.exists():
    try:
        subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=12',
            '--include=fusion_agesense32*.json','--include=fusion_agesense32*_pairs.npz','--include=fusion_agesense32*_initial.npz',
            '--exclude=*','3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(out)+'/'],check=True,timeout=220)
    except subprocess.SubprocessError as exc:
        print(exc,flush=True)
    if all((out/('fusion_agesense32_'+lab+suffix)).exists() for lab in ('C','D') for suffix in ('.json','_pairs.npz','_initial.npz')):
        subprocess.run([sys.executable,str(here/'age_fusion.py')],env=dict(os.environ,OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1'),check=True)
    if not target.exists():time.sleep(30)
