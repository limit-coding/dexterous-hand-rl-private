"""Archive the completed legacy cohort after the material setter timing correction."""
import json
from pathlib import Path
import subprocess
import time

folder = Path(__file__).resolve().parents[1]
source = 'a800:/fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/run/'
stem = 'fusion_padmaterial16_319784'
report = folder / (stem + '.json')
while True:
    try:
        subprocess.run([
            'rsync', '-az', '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=10',
            '--include=' + stem + '.json', '--exclude=*', source, str(folder) + '/'
        ], timeout=180, check=True)
        if report.exists() and json.loads(report.read_text())['seed'] == 319784:
            print('单批旧材料参数已归档', flush=True)
            break
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        print(exc, flush=True)
    time.sleep(55)
