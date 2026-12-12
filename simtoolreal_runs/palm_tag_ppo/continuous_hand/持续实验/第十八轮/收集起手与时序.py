"""Collect the prespecified startup replay and evaluate frozen position predictions."""
from pathlib import Path
import json
import subprocess
import sys
import time
folder=Path(__file__).resolve().parent
a='a800:/fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/run/'
b='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
stem='fusion_spawnfixture18_B'
def sync(patterns,remote):
    subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',
                    *['--include='+s for s in patterns],'--exclude=*',remote,str(folder)+'/'],check=True,timeout=180)
while True:
    try:
        sync([stem+'_startup.npz',stem+'_initial.npz'],a)
        if (folder/(stem+'_startup.npz')).exists() and not (folder/'相同扰动下的起手对比/选样与掉落.json').exists():
            subprocess.run([sys.executable,str(folder/'回放配对起手.py'),stem],check=True)
        sync(['fusion_spawngrid18*.json'],b)
        subprocess.run([sys.executable,str(folder/'起点偏移与掉落.py')],check=True)
        g=folder/'摆放与读写时序/评估网格.py'
        if g.exists():
            subprocess.run([sys.executable,str(g)],check=True)
        risk=folder/'起点敏感性独立复核.json'
        if risk.exists() and json.loads(risk.read_text())['complete'] and (folder/'摆放时序网格两批.json').exists():
            break
    except (subprocess.CalledProcessError,subprocess.TimeoutExpired,json.JSONDecodeError) as exc:
        print(exc,flush=True)
    time.sleep(45)
