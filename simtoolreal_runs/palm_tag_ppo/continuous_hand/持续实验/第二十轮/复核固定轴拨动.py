"""Compare smoothness and alignment only on starts on which both policies completed the minute."""
import json
from pathlib import Path
import sys
import time

import numpy as np

folder = Path(__file__).resolve().parent
root = folder.parents[1]
sys.path.insert(0, str(root))
from pad_motion_pairs import compare

base = folder.parent / '第十八轮'
plans = [
    (base, 'fusion_spawnppo18_', [618734, 285641], ['update_0_scan', 'update_12_scan'], '普通微调'),
    (folder, 'fusion_support20_', [958471, 284963], ['base_scan', 'support_scan'], '支撑微调'),
]


def process(parent, prefix, seeds, names, title):
    paths = [parent/(prefix + str(s) + '.json') for s in seeds]
    for i, batch in enumerate(([paths[0]], paths), start=1):
        output = folder / (title + '固定轴与顺滑度_%d批.json' % i)
        if output.exists() or not all(p.with_name(p.stem + '_successful_poses.npz').exists() for p in batch):
            continue
        shared = []
        for p in batch:
            arm = {r['condition']: r for r in json.loads(p.read_text())['rows']}
            shared.append(int(np.logical_and(arm[names[0]]['passed'], arm[names[1]]['passed']).sum()))
        if not all(shared):
            result = dict(arms=names, shared_passes_by_seed=shared, comparable=False)
        else:
            result = compare(batch, names)
            assert result['shared_passes'] == sum(shared)
        tmp = output.with_suffix('.tmp')
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
        tmp.replace(output)


if __name__ == '__main__':
    while True:
        for plan in plans:
            process(*plan)
        if all((folder/(p[-1]+'固定轴与顺滑度_2批.json')).exists() for p in plans):
            break
        time.sleep(50)
