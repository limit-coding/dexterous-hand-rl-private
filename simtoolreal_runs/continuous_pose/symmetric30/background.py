"""Resume symmetric training or score each published checkpoint."""
import json
from pathlib import Path
import subprocess
import sys
import time

from training_loop import worker

root = Path(__file__).resolve().parent


def assess():
    while True:
        for epoch in worker.published():
            checkpoint = worker.SAVED / str(epoch)
            for seed in (1040621, 1040622):
                output = checkpoint / f'{seed}.json'
                if not output.exists():
                    with output.with_suffix('.log').open('a') as log:
                        subprocess.run(
                            [sys.executable, 'evaluate.py', str(checkpoint / 'config.yaml'),
                             str(checkpoint / 'model.pth'), str(output), str(seed), '30'],
                            stdout=log, stderr=subprocess.STDOUT, check=True, cwd=root)
                    print(json.loads(output.read_text()), flush=True)
        time.sleep(45)


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        initial = root.parent / 'angle30_pilot/training_loop/checkpoints/42200/model.pth'
        worker.train(initial, 42200)
    elif sys.argv[1] == 'assess':
        assess()
