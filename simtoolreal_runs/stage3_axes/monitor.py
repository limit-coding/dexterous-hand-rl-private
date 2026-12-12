"""Freeze and measure three stage-3 checkpoints. Run on the evaluation GPU."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import torch

root = Path(__file__).resolve().parent
run = root / 'run'
experiment = run / 'runs/00_GMH15CubeV2_measured7_s0'
config = experiment / 'config.yaml'
checks = root / 'checks'
checks.mkdir(exist_ok=True)


def freeze(epoch, dest):
    while True:
        paths = list(experiment.glob(f'nn/*_ep_{epoch}_*.pth'))
        paths += [experiment/'last/model.pth', experiment/'last/model.pth.old']
        for path in paths:
            if not path.is_file():
                continue
            try:
                # Only publish the exact epoch, read successfully in its entirety.
                with path.open('rb') as source:
                    checkpoint = torch.load(source, map_location='cpu')
                    if checkpoint[0]['epoch'] != epoch:
                        continue
                    torch.save(checkpoint, dest.with_suffix('.tmp'))
                    dest.with_suffix('.tmp').replace(dest)
                    return
            except (OSError, EOFError, RuntimeError):
                continue
        if (run/'DONE').exists():
            raise RuntimeError(f'Checkpoint {epoch} missing')
        os.kill(int((root/'trainer.pid').read_text()), 0)
        time.sleep(30)


def test(model, name, seed, angles=None):
    output = model.parent / (name + '.json')
    if not output.exists():
        command = [sys.executable, str(root/'evaluate.py'), str(config), str(model),
                   str(output), '--seed', str(seed)]
        if angles:
            command += ['--angles'] + list(map(str, angles))
        for attempt in range(2):
            with output.with_suffix('.log').open('a') as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode == 0:
                break
            if attempt:
                result.check_returncode()
            time.sleep(10)
    return all(row['passed'] >= 80 for row in json.loads(output.read_text())['rows'])


for epoch in (28800, 29000, 29200):
    folder = checks / str(epoch)
    folder.mkdir(exist_ok=True)
    model = folder/'model.pth'
    if not model.exists():
        freeze(epoch, model)
    if test(model, 'selection', 743921) and test(model, 'independent', 900000+epoch):
        test(model, 'interpolation', 950000+epoch, [-2.5, 2.5])
        (root/'verified_epoch.txt').write_text(str(epoch))
        break
(root/'monitor_done').touch()
