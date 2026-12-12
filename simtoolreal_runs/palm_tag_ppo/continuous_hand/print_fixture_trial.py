"""Test joint placement tolerances with print inertia and initial tilt."""
import argparse
import json

from common import here, np
from finger_palm_material import settled_policy
from matched_handoff import compare
from print_dynamics_trial import set_cube_dynamics


def run(args):
    root = here / 'run'
    estimate = json.loads((root / 'printed_cube_inertia.json').read_text())
    mass = estimate['slicer_mass_g'] / 1000
    moment = mass * .054**2 / 6 * np.asarray(estimate['diag_ratios_to_uniform'])
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, 63719]))
    direction = rng.normal(size=(args.n, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    half = np.deg2rad(rng.uniform(-5., 5., args.n)) / 2.
    tilted = np.column_stack((direction*np.sin(half[:,None]), np.cos(half)))
    flat = np.tile([0.,0.,0.,1.], (args.n,1))
    quats = np.stack((flat,flat,flat,tilted,tilted,tilted))
    scales = np.ones((6, 3))
    scales[[1,4], 1:] = 1/6
    scales[[2,5], :] = 1/6
    def configure(sim, layout):
        set_cube_dynamics(sim, layout, [mass]*6, [moment]*6)
    library = json.loads((root / 'entry_library8.json').read_text())
    weights = library['weights'][library['names'].index('sixth')]
    args.steps = 3000
    args.radius_mm = 3.
    rows = compare(args, [0]*6, configure, settled_policy(weights), offset_scales=scales, initial_quats=quats)
    names = ['flat_wide', 'flat_tight_yz', 'flat_tight_all',
             'tilted_wide', 'tilted_tight_yz', 'tilted_tight_all']
    for name,row in zip(names,rows):
        row.update(condition=name,hold_ticks=30)
    report = dict(seed=args.seed, n=args.n, rows=rows, print_model=estimate, weights=weights)
    (root / (args.out + '.json')).write_text(json.dumps(report, allow_nan=False))
    print([(r['condition'],sum(r['passed']),sum(r['drops'])) for r in rows], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--out', required=True)
    run(p.parse_args())
