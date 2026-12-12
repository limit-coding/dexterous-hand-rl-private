"""Long-running training and scoring workers for the three fixed GMH15 axes."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
BATCH = 200
FIRST = 29200
EXPERIMENT = '00_GMH15CubeV2_measured7_s0'
SAVED = HERE / 'checkpoints'
RUNS = HERE / 'batches'
SAVED.mkdir(exist_ok=True)
RUNS.mkdir(exist_ok=True)


def put(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def run(command, cwd, log):
    with log.open('a') as stream:
        subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, check=True,
                       pass_fds=(9,))


def published():
    return sorted(int(p.parent.name) for p in SAVED.glob('*/ready.json'))


def epoch_in(model):
    import torch
    return int(torch.load(model, map_location='cpu')[0]['epoch'])


def finalize(folder, target, model, config):
    if epoch_in(model) != target:
        raise ValueError('Wrong checkpoint epoch')
    record = SAVED / str(target)
    record.mkdir(exist_ok=True)
    link = record/'model.pth'
    if not link.exists():
        os.link(model, link)
    shutil.copyfile(config, record/'config.yaml')
    put(record/'ready.json', {'epoch': target, 'batch': str(folder), 'time': time.time()})


def train(initial_model=None, initial_epoch=FIRST):
    options = json.loads((STAGE/'run/launch.json').read_text())[2:]
    while True:
        checkpoints = published()
        start = checkpoints[-1] if checkpoints else initial_epoch
        target = start + BATCH
        model = SAVED/str(start)/'model.pth' if checkpoints else (
            initial_model or STAGE/'checks'/str(start)/'model.pth')
        folder = RUNS / str(target)
        folder.mkdir(exist_ok=True)
        attempts = sorted(folder.glob('attempt-*'))
        for previous in reversed(attempts):
            exp = previous/'runs'/EXPERIMENT
            finals = sorted((exp/'nn').glob(f'*_ep_{target}_*.pth'))
            if finals:
                try:
                    finalize(previous, target, finals[-1], exp/'config.yaml')
                    break
                except (RuntimeError, EOFError, OSError, ValueError):
                    pass
            # A killed process can leave a partial file; keep the last published
            # checkpoint until a complete, newer recovery point has been verified.
            for recovery in (exp/'last/model.pth', exp/'last/model.pth.old'):
                if recovery.is_file():
                    try:
                        e = epoch_in(recovery)
                    except (RuntimeError, EOFError, OSError, ValueError):
                        continue
                    if e == target:
                        finalize(previous, target, recovery, exp/'config.yaml')
                        break
                    if start < e < target:
                        model = recovery
                        break
            if (SAVED/str(target)/'ready.json').exists() or model.parent.name=='last':
                break
        if (SAVED/str(target)/'ready.json').exists():
            continue
        attempt = folder/f'attempt-{len(attempts)+1:04d}'
        attempt.mkdir()
        # Upstream replaces this symlink on the first improvement.
        exp = attempt/'runs'/EXPERIMENT
        (exp/'best').mkdir(parents=True)
        (exp/'best/model.pth').symlink_to('../nn/'+EXPERIMENT+'.pth')
        updates = {'checkpoint': model, 'hydra.run.dir': attempt, 'train.params.config.max_epochs': target}
        args = [f'{o.split("=",1)[0]}={updates[o.split("=",1)[0]]}' if o.split('=',1)[0] in updates else o for o in options]
        put(HERE/'training.json', {'start': start,'target': target,'model': str(model),'log': str(attempt/'train.log'), 'started': time.time()})
        run([sys.executable, str(STAGE/'train.py')] + args, attempt, attempt/'train.log')
        final = next((exp/'nn').glob(f'*_ep_{target}_*.pth'))
        finalize(attempt, target, final, exp/'config.yaml')
        # Reclaim only redundant training copies generated in this completed batch.
        # The final hard-linked weights, config, scores, logs and older experiments remain available.
        for duplicate in list((exp/'nn').glob('*.pth')) + list((exp/'last').glob('model.pth*')):
            if not duplicate.is_symlink():
                duplicate.unlink()


def evaluate(folder, name, seed, extra=None):
    result = folder/(name+'.json')
    if not result.is_file():
        command = [sys.executable, str(STAGE/'evaluate.py'), str(folder/'config.yaml'), str(folder/'model.pth'),
                   str(result), '--seed', str(seed)] + (extra or [])
        run(command, STAGE, folder/(name+'.log'))
    return all(r['passed'] >= 80 for r in json.loads(result.read_text())['rows'])


def assess():
    while True:
        epochs = [e for e in published() if not (SAVED/str(e)/'evaluated.json').exists()]
        if not epochs:
            time.sleep(20)
            continue
        epoch = epochs[0]
        folder = SAVED/str(epoch)
        verified = False
        if evaluate(folder, 'selection', 743921):
            verified = evaluate(folder, 'independent', 900000 + epoch)
            if verified:
                evaluate(folder, 'interpolation', 950000 + epoch, ['--angles','-2.5','2.5'])
                put(HERE/'verified.json', {'epoch': epoch,'path': str(folder)})
        put(folder/'evaluated.json', {'epoch': epoch,'verified': verified, 'time': time.time()})


if __name__ == '__main__':
    {'train': train, 'assess': assess}[sys.argv[1]]()
