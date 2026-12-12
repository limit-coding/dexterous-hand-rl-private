import json
from pathlib import Path
import sys
import time
from training_loop import worker

root = Path(__file__).resolve().parent
base = root / 'initial'


def measure(folder, seed, name):
    target = folder / (name + '.json')
    if not target.exists():
        worker.run([sys.executable, str(root/'evaluate.py'), str(folder/'config.yaml'),
                    str(folder/'model.pth'), str(target), str(seed)],root, folder/(name+'.log'))
    return json.loads(target.read_text())


def assess():
    baseline = measure(base, 120011, 'baseline')
    baseline_spatial = next(r['three_and_survive'] for r in baseline['groups'] if r['task']=='spatial')
    while True:
        for epoch in worker.published():
            folder = worker.SAVED / str(epoch)
            if (folder/'evaluated.json').exists():
                continue
            score = measure(folder, 120011, 'selection')
            spatial = next(r['three_and_survive'] for r in score['groups'] if r['task']=='spatial')
            if spatial >= baseline_spatial + 20 or any(r['three_and_survive'] >= 80 for r in score['groups']):
                score = measure(folder, 710000+epoch, 'independent')
            worker.put(folder/'evaluated.json',{'epoch':epoch,'time':time.time()})
        time.sleep(15)


if sys.argv[1] == 'train':
    worker.train(base/'model.pth',28600)
else:
    assess()
