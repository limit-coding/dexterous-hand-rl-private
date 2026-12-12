from pathlib import Path
import json
import subprocess
import sys
import time
from zipfile import BadZipFile

folder=Path(__file__).resolve().parent
source=folder/'指腹相对滑移'
sys.path.insert(0,str(source))
from measure_slip import evaluate
from review import compare
remote='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
if __name__=='__main__':
    while not (folder/'指腹滑移两批.json').exists():
        try:
            subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',
                            '--include=fusion_slip21*.json','--include=fusion_slip21*_contacts.npz','--exclude=*',
                            remote,str(folder)+'/'],check=True,timeout=240)
            results=[]
            for label in 'AB':
                base=folder/('fusion_slip21_'+label)
                result=base.with_name(base.stem+'_slip.json')
                if not (base.with_suffix('.json').exists() and base.with_name(base.stem+'_contacts.npz').exists()):
                    continue
                if not result.exists():
                    evaluate(base)
                results.append(result)
                if label=='A' and not (folder/'指腹摩擦配对录像/选样记录.json').exists():
                    subprocess.run([sys.executable,str(source/'replay_pair.py'),str(base)],check=True)
            if len(results)==2:
                (folder/'指腹滑移两批.json').write_text(json.dumps(compare(results),indent=2,allow_nan=False))
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as exc:
            print(exc,flush=True)
        time.sleep(50)
