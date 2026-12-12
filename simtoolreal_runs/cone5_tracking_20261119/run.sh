#!/usr/bin/env bash
set -eo pipefail
source /tmp/lc_gmh15/environment.sh
set -u
base="$HOME/simtoolreal-gmh15-3090"
old="$base/cone5_20261119"
work="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir "$work/run"
python - "$old" "$work" <<'PY'
import json
from pathlib import Path
import subprocess
import sys
old, work = map(Path, sys.argv[1:])
output = work / 'run'
model, = (old/'run').glob('runs/00_*/nn/*ep_32000_rew__*.pth')
previous = json.loads((old/'run/launch.json').read_text())
overrides = {'checkpoint': str(model), 'hydra.run.dir': str(output), 'train.params.config.max_epochs': '34000'}
command = [sys.executable, str(work/'train_tracking.py')]
for option in previous[2:]:
    key = option.split('=',1)[0]
    command.append(key+'='+overrides[key] if key in overrides else option)
command.append('+task.env.crossAxisScale=900')
(output/'launch.json').write_text(json.dumps(command,indent=2))
with (output/'train.log').open('w') as log:
    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
(output/'DONE').touch()
PY
run="$work/run/runs/00_GMH15CubeV2_measured7_s0"
final=("$run"/nn/*ep_34000_rew__*.pth)
test -s "${final[0]}"
mkdir "$work/eval_final"
python "$old/scripts/evaluate_steering.py" "$run/config.yaml" "${final[0]}" "$work/eval_final/probe.npz" --tilt-deg 5 > "$work/eval_final/eval.log" 2>&1
python "$old/scripts/summarize_steering.py" "$work/eval_final" > "$work/eval_final/summary.log"
