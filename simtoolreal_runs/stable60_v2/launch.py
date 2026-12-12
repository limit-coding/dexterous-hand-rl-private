from pathlib import Path
import json
import hashlib
import sys
import subprocess
base = Path('/tmp/lc_gmh15/artifacts/3090/spinX')
work = Path(__file__).resolve().parent
parent = base/'review_20261119_first/model.pth'
assert hashlib.sha256(parent.read_bytes()).hexdigest() == 'df08236aee58abe74e893b50291c08f80c6b6939568ce2c4202f325a0cdbd7d4'
run = work/'run'
run.mkdir()
options = json.loads((base/'launch.json').read_text())['command'][3:]
replace = {'checkpoint':str(parent), 'hydra.run.dir':str(run), 'train.params.config.max_epochs':'30000', '+task.env.spinPositionRadius':'0.09'}
cmd = [sys.executable,str(work/'train.py')]
for option in options:
    key = option.partition('=')[0]
    cmd.append(key+'='+replace[key] if key in replace else option)
cmd += ['task.env.episodeLength=3001','+task.env.successBonus=35']
(run/'launch.json').write_text(json.dumps(cmd,indent=2))
with (run/'train.log').open('w') as log:
    subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
(run/'DONE').touch()
