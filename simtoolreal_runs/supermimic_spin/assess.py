from pathlib import Path
import json
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
run=here/'run'
def evaluate(model,kind,seed):
    output=model.with_suffix('.'+kind+'.json')
    if not output.exists():
        with model.with_suffix('.'+kind+'.log').open('a') as log:
            subprocess.run([sys.executable,str(here/'evaluate.py'),str(model),str(output),str(seed)],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    return json.loads(output.read_text())
while not (run/'VERIFIED.json').exists() and not (here/'PAUSED').exists():
    pending=sorted(p for p in run.glob('actor-*.pt') if not p.with_suffix('.scored').exists())
    if not pending:
        time.sleep(5)
        continue
    model=pending[-1]
    result=evaluate(model,'screen',320711)
    print(result,flush=True)
    previous = [json.loads(p.read_text())['passed'] for p in run.glob('actor-*.independent.json')]
    milestone = any(max(previous,default=0)<k<=result['passed'] for k in (1,50,80,92))
    if milestone or result['passed']>=92:
        confirm=evaluate(model,'independent',9500000+result['iteration'])
        print(confirm,flush=True)
        if confirm['passed']>=92 and confirm['drops']==0 and confirm['median_turns']>=20 and confirm['median_last10']>=3:
            tmp=run/'VERIFIED.tmp'
            tmp.write_text(json.dumps(confirm,indent=2))
            tmp.replace(run/'VERIFIED.json')
    model.with_suffix('.scored').touch()
