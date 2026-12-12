"""Fit the onset time and starting phase of the first limited stroke."""
import argparse
import json
from itertools import product

from common import here, np, torch
from cube_dynamics import set_cube_dynamics
from matched_handoff import compare
from motor_slew import CountLimiter
from train_grasp_transition import GraspTransition


def run(args):
    root = here / 'run'
    cal = json.loads((root / 'motor_counts11.json').read_text())
    estimate = json.loads((root / 'printed_cube_inertia.json').read_text())
    weights = json.loads((root / 'entry_library8.json').read_text())['weights'][1]
    options = [(0., 0.)]
    if args.mode == 'fit':
        options += list(product((-.60, -.30, 0., .25), (-.24, -.12, .12, .24)))
        options += [(-.60, 0.), (-.30, 0.), (.25, 0.)]
    else:
        parent = json.loads((root / (args.previous + '.json')).read_text())
        assert parent['seed'] != args.seed
        ranked = sorted(parent['rows'], key=lambda row: row['score'], reverse=True)
        challengers = [tuple(r['entry']) for r in ranked if any(r['entry'])]
        options += challengers[:4 if args.mode == 'select' else 1]

    def configure(sim, layout):
        mass = estimate['slicer_mass_g'] * .001
        inertia = mass * .054**2 / 6 * np.asarray(estimate['diag_ratios_to_uniform'])
        set_cube_dynamics(sim, [layout.ravel()], [mass], [inertia])

    def make_policy(params, device, layout):
        for ids, (onset, phase) in zip(layout, options):
            params[ids, 7] += onset
            params[ids, 8] += phase
        ctrl = GraspTransition(params, device, np.tile(weights, (len(params), 1)))
        limiter = CountLimiter(cal, np.full(len(params), 8000.), device)
        tick = 0

        def command(obs):
            nonlocal tick
            tick += 1
            if tick <= 30:
                return torch.zeros((len(params), 7), device=device)
            return limiter.apply((obs[:, -1, 7:14]+1)*.5, ctrl(obs))
        return command

    rows = compare(args, [0]*len(options), configure, make_policy)
    for entry, row in zip(options, rows):
        row.update(entry=entry, hold_ticks=30,
                   score=float(np.mean(row['passed']) - .35*np.mean(row['drops'])))
    result = dict(seed=args.seed, mode=args.mode, n=args.n, radius_mm=args.radius_mm,
                  steps=args.steps, previous=args.previous, rows=rows)
    (root / (args.out+'.json')).write_text(json.dumps(result, allow_nan=False))
    print([(r['entry'], sum(r['passed']), sum(r['drops'])) for r in rows], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['fit','select','validate'], required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--radius-mm', type=float, default=.5)
    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--previous')
    p.add_argument('--out', required=True)
    run(p.parse_args())
