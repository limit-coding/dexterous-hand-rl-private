"""Narrow a single Cartesian placement tolerance while holding control and orientation fixed."""
import argparse
import json

from common import here, np
from finger_palm_material import settled_policy
from matched_handoff import compare


def run(args):
    root = here / 'run'
    arms = ['wide', 'tight_x', 'tight_y', 'tight_z', 'tight_all']
    widths = np.full((len(arms), 3), 3.)
    widths[1:4] = np.where(np.eye(3, dtype=bool), .5, 3.)
    widths[4] = .5
    library = json.loads((root / 'entry_library8.json').read_text())
    weights = library['weights'][library['names'].index('sixth')]
    args.steps = 3000
    args.radius_mm = 3.
    rows = compare(args, [0] * len(arms), batched_policy=settled_policy(weights),
                   offset_scales=widths / args.radius_mm)
    for arm, width, row in zip(arms, widths, rows):
        row.update(condition=arm, half_width_mm=width.tolist(), hold_ticks=30)
    report = dict(seed=args.seed, n=args.n, rows=rows, weights=weights)
    (root / (args.out + '.json')).write_text(json.dumps(report, allow_nan=False))
    print([(row['condition'], sum(row['passed']), sum(row['drops'])) for row in rows], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--n', type=int, required=True)
    parser.add_argument('--out', required=True)
    run(parser.parse_args())
