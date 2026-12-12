import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
prior = root.parent / 'stable60_v2'
parent = prior / 'checks/28600/model.pth'
assert hashlib.sha256(parent.read_bytes()).hexdigest() == 'e6d6826e9889c1fa19e45b174f3ce2cf5e4fce602bdf9ca8cef52ce84cd4e7ee'
run = root / 'run'
run.mkdir()
options = json.loads((prior / 'run/launch.json').read_text())[2:]
replace = {'checkpoint': parent, 'hydra.run.dir': run, 'train.params.config.max_epochs': 29200}
command = [sys.executable, str(root/'train.py')]
for option in options:
    key = option.split('=', 1)[0]
    command.append(f'{key}={replace[key]}' if key in replace else option)
(run/'launch.json').write_text(json.dumps(command, indent=2))
with (run/'train.log').open('w') as log:
    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
(run/'DONE').touch()
