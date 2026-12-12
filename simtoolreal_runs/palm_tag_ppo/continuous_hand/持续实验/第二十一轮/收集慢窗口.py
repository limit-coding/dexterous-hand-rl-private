from pathlib import Path
import json
import os
import subprocess
import sys
import time

folder = Path(__file__).resolve().parent
remote = 'a800:/fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/run/'
model = folder/'持续旋转预警模型.json'
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', OMP_NUM_THREADS='1')
while not all((folder/('持续旋转预警_'+s+'.json')).exists() for s in 'AB'):
    try:
        subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=10',
                        '--include=fusion_slow21*.json','--include=fusion_slow21*_examples.npz',
                        '--exclude=*',remote,str(folder)+'/'], check=True, timeout=180)
        for label in ('fit','A','B'):
            archive = folder / ('fusion_slow21_'+label+'_examples.npz')
            output = model if label=='fit' else folder/('持续旋转预警_'+label+'.json')
            if archive.exists() and not output.exists() and (label=='fit' or model.exists()):
                subprocess.run([sys.executable,str(folder/'慢窗口预警/fit_warning.py'),label], env=env, check=True)
    except (subprocess.SubprocessError,json.JSONDecodeError) as exc:
        print(exc,flush=True)
    time.sleep(50)
