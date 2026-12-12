from pathlib import Path
import json
import os
import subprocess
import sys
import time
from zipfile import BadZipFile

here=Path(__file__).resolve().parent
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
while not (here/'非线性角度复验_CD.json').exists():
    try:
        subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=12',
            '--include=fusion_earlyangle34_?.json','--include=fusion_earlyangle34_?_hand.npz',
            '--include=fusion_earlyangle34_?_initial.npz','--exclude=*',
            '3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(here)+'/'],timeout=240,check=True)
        if all((here/('fusion_earlyangle34_'+lab+ext)).exists() for lab in 'CD' for ext in ('.json','_hand.npz','_initial.npz')):
            for script in ('estimate.py','nonlinear.py'):
                subprocess.run([sys.executable,str(here/script),'CD'],env=env,check=True)
            break
    except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as e:
        print(e,flush=True)
    time.sleep(50)
