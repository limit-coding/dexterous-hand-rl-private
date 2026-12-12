from pathlib import Path
import subprocess
import sys
import time
import json
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from pad_risk_results import summarize
seeds=[973526,416732]
while True:
    try:
        subprocess.run(['rsync','-a','-e','ssh -o BatchMode=yes -o ConnectTimeout=8','--include=fusion_padrisk16*.json',
                        '--exclude=*','3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(folder)+'/'],
                       timeout=90,check=True)
        files=[folder/f'fusion_padrisk16_{s}.json' for s in seeds]
        for file in files:
            out=file.with_name(file.stem+'_pairs.json')
            if file.exists() and not out.exists():
                out.write_text(json.dumps(summarize([file]),indent=2,allow_nan=False))
        if all(p.exists() for p in files):
            (folder/'起手修正两批对照.json').write_text(json.dumps(summarize(files),indent=2,allow_nan=False))
            break
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError,json.JSONDecodeError) as exc:
        print(exc,flush=True)
    time.sleep(55)
