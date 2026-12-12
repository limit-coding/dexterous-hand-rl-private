import hashlib
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
parent = root/'initial/model.pth'
assert hashlib.sha256(parent.read_bytes()).hexdigest() == 'e6d6826e9889c1fa19e45b174f3ce2cf5e4fce602bdf9ca8cef52ce84cd4e7ee'
base = json.loads((root/'base.json').read_text())
modified = {'task.env.targetDegrees':'90','task.env.holdSteps':'3','+task.env.axisSpinScale':'0',
            '+task.env.successBonus':'150','+task.env.goalRequireStill':'false'}
args = [s if s.partition('=')[0] not in modified else s.partition('=')[0]+'='+modified[s.partition('=')[0]] for s in base]
mix = '[0.65,0.25,0.10]' if sys.argv[1]=='3090' else '[0.20,0.25,0.55]'
args.extend(['task.env.initialToleranceDegrees=10','task.env.targetToleranceDegrees=10','+task.env.evalToleranceDegrees=10',
             '+task.env.rotProgressScale=150','+task.env.rotDenseScale=2','+task.env.poseMix='+mix])
(root/'run').mkdir(exist_ok=True)
(root/'run/launch.json').write_text(json.dumps(args,indent=2))
