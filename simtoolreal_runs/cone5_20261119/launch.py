"""Launch a bounded continuation with the parent's PPO settings; preserve the original run."""
import json
from pathlib import Path
import subprocess
import sys

base = Path('/tmp/lc_gmh15/artifacts/3090/spinX')
output = Path(sys.argv[1]).resolve()
output.mkdir(parents=True, exist_ok=False)
parent, = base.glob('runs/00_*/nn/*ep_30000_rew__*.pth')
old = json.loads((base / 'launch.json').read_text())['command']
options = [arg for arg in old[3:] if arg.split('=', 1)[0] not in
           ('checkpoint', 'hydra.run.dir', 'train.params.config.max_epochs')]
command = [sys.executable, str(Path(__file__).with_name('train_cone.py').resolve()), *options,
           f'checkpoint={parent}', f'hydra.run.dir={output}', 'train.params.config.max_epochs=32000',
           '+task.env.coneHalfAngleDeg=5.0', 'task.env.actionDelta=0.020', '+task.env.actionRateScale=0.05']
(output / 'launch.json').write_text(json.dumps(command,indent=2))
with (output/'train.log').open('w') as log:
    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
(output/'DONE').touch()
