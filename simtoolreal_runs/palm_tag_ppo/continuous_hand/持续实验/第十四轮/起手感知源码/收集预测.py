import subprocess
import sys
import time
from pathlib import Path

folder=Path(__file__).resolve().parents[1]
root=folder.parents[1]
seeds=[459218,817635,629473]
while True:
    try:
        subprocess.run(['rsync','-a','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',
                        '--include=fusion_padobserver14*.json','--include=fusion_padobserver14*_hand.npz',
                        '--exclude=*','3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(folder)+'/'],
                       check=True,timeout=90)
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
        print(exc,flush=True)
    paths=[folder/f'fusion_padobserver14_{s}.json' for s in seeds]
    if all(p.exists() and p.with_name(p.stem+'_hand.npz').exists() for p in paths):
        subprocess.run([sys.executable,str(root/'pad_start_prediction.py'),str(folder/'起手感知外部验证.json'),*paths],check=True)
        break
    time.sleep(55)
