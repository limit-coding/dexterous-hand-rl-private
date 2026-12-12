from pathlib import Path
import hashlib
import json
import subprocess
import time
from zipfile import BadZipFile
from alarm import load,fit,test,pool,write
here=Path(__file__).resolve().parent.parent
model=here/'提前400毫秒冻结模型.json'
result=here/'提前400毫秒近掌预报两批.json'
def ready(lab):
    p=here/f'fusion_sense29_{lab}.json'
    return p.is_file() and p.with_name(p.stem+'_hand.npz').is_file()
def run():
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=8 -o BatchMode=yes',
       '--include=fusion_sense29*.json','--include=fusion_sense29*_hand.npz','--include=fusion_sense29*_initial.npz','--exclude=*',
       '3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(here)+'/'],check=True,timeout=240)
    if not model.is_file() and ready('fit'):
        write(model,fit(load('fit')))
    if not model.is_file():
        return
    frozen=json.loads(model.read_text())
    sha=hashlib.sha256(model.read_bytes()).hexdigest()
    tests=[]
    for lab in 'AB':
        if not ready(lab):
            return
        path=here/f'换指预报_{lab}.json'
        if not path.exists():
            r=test(frozen,load(lab))
            r['model_sha256']=sha
            write(path,r)
        entry=json.loads(path.read_text())
        assert entry['model_sha256']==sha
        tests.append(entry)
    out=pool(tests)
    out['model_sha256']=sha
    write(result,out)

if __name__=='__main__':
    while not result.is_file():
        try:
            run()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as exc:
            print(exc,flush=True)
        time.sleep(35)
