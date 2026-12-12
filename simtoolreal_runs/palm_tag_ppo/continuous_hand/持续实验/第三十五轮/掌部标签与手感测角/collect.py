from pathlib import Path
import os
import subprocess
import sys
import time
here=Path(__file__).resolve().parent
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',MPLBACKEND='Agg')
def run(script,*args):
    subprocess.run([sys.executable,str(here/script),*args],env=env,check=True)
for lab in 'AB':
    stem='fusion_camearly35_'+lab
    extensions=['.json','_camera.npz','_hand.npz','_initial.npz']
    while not all((here/(stem+ext)).exists() for ext in extensions):
        try:
            subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=12',
                *['--include='+stem+ext for ext in extensions],'--exclude=*',
                '3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(here)+'/'],check=True,timeout=180)
        except subprocess.SubprocessError as err:
            print(err,flush=True)
        if not all((here/(stem+ext)).exists() for ext in extensions):time.sleep(20)
    if not (here/(lab+'_标签测量.npz')).exists():run('render.py',lab)
run('evaluate.py')
