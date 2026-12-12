"""Collect each completed condition once; reproduce the window decomposition across placement ranges."""
from pathlib import Path
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
records=here.parents[1]/'第三十三轮'
remote='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
for setting in ('tight','wide'):
    for lab in 'AB':
        stem='fusion_fixturemu33_'+lab+'_'+setting
        while not all((records/(stem+s)).exists() for s in ['.json','_initial.npz','_gates.json']):
            time.sleep(45)
        trace=here/(stem+'_trace.npz')
        while not trace.exists():
            try:
                subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=12',remote+trace.name,str(here)+'/'],check=True,timeout=240)
            except subprocess.SubprocessError as exc:
                print(exc,flush=True)
                time.sleep(45)
    subprocess.run([sys.executable,str(here/'decompose.py'),setting],check=True)
