from pathlib import Path
import json
import re
import time
import fcntl
import subprocess

root=Path(__file__).resolve().parent
paused = (root/'PAUSED').exists()
state=json.loads((root/'training_loop/training.json').read_text())
log=Path(state['log'])
with log.open('rb') as f:
    f.seek(max(log.stat().st_size-80000,0))
    lines=f.read()
epochs=re.findall(rb'\n  epoch +: ([0-9,]+) /',lines)
state.update(epoch=epochs[-1].decode() if epochs else None, log_age_s=int(time.time()-log.stat().st_mtime), files={})
for role in ('train','assess'):
    if paused:
        break
    with (root/(role+'.lock')).open('a') as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            continue
        # Lock ownership was lost (e.g. a host reboot). The starter checks it again.
        fcntl.flock(f,fcntl.LOCK_UN)
        with (root/(role+'-watch.log')).open('a') as out:
            subprocess.Popen(['/bin/bash',str(root/'start.sh'),role],cwd=root,stdin=subprocess.DEVNULL,stdout=out,stderr=out,start_new_session=True)
paths=[root/'initial/baseline.json']
folders=sorted((root/'training_loop/checkpoints').glob('*/ready.json'),key=lambda x:int(x.parent.name))
for p in folders:
    paths.extend([p.parent/'selection.json',p.parent/'independent.json'])
for p in paths:
    if p.exists():state['files'][p.parent.name+'/'+p.stem]=json.loads(p.read_text())
pilot = root / 'angle30_pilot'
if pilot.is_dir():
    state['reversal_comparisons'] = [
        json.loads(p.read_text()) for p in sorted((pilot/'results').glob('[0-9][0-9][0-9][0-9][0-9].json'))
    ]
symmetric = root / 'symmetric30'
if (symmetric / 'background.sh').is_file():
    for role, gpu in [('train', '5'), ('assess', '1')]:
        if paused:
            break
        with (symmetric / (role + '.lock')).open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            fcntl.flock(lock, fcntl.LOCK_UN)
            with (symmetric / (role + '-watch.log')).open('a') as log:
                subprocess.Popen(['bash', 'background.sh', role, gpu], cwd=symmetric,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    records = list((symmetric / 'baseline').glob('[0-9]*.json'))
    records.extend((symmetric / 'training_loop/checkpoints').glob('*/[0-9]*.json'))
    state['symmetric30'] = [json.loads(p.read_text()) for p in sorted(records)]
state['paused'] = paused
print(json.dumps(state))
