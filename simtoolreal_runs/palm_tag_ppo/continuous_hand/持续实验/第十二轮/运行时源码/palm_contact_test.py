"""Test sensitivity to the rigid palm's material and cube collision pair, with the original policy."""
import argparse
import json
from common import here
from matched_handoff import compare

CONDITIONS = ('original', 'palm_friction_zero', 'palm_cube_pair_disabled')
EXCLUSION_BIT = 1 << 20


def configure(sim, layout, conditions=CONDITIONS):
    assert len(conditions)==len(layout) and all(c in CONDITIONS for c in conditions)
    expected = float(sim.cfg['env']['friction'])
    counts = []
    def properties(env):
        hand = sim.gym.find_actor_handle(env, 'gmh15')
        cube = sim.gym.find_actor_handle(env, 'cube')
        palm = sim.gym.find_actor_rigid_body_handle(env, hand, 'right_palm_link')
        shapes = sim.gym.get_actor_rigid_body_shape_indices(env, hand)
        shape_range = shapes[palm]
        palm_shapes = range(shape_range.start, shape_range.start + shape_range.count)
        assert palm >= 0 and len(palm_shapes) > 0
        return hand, cube, palm_shapes
    for condition, indices in zip(conditions, layout):
        for j in indices:
            env = sim.envs[j]
            hand, cube, palm = properties(env)
            hand_props = sim.gym.get_actor_rigid_shape_properties(env, hand)
            cube_props = sim.gym.get_actor_rigid_shape_properties(env, cube)
            assert all(not (s.filter & EXCLUSION_BIT) for s in [*hand_props, *cube_props])
            if condition == 'palm_friction_zero':
                for i in palm:
                    hand_props[i].friction = 0.
                sim.gym.set_actor_rigid_shape_properties(env, hand, hand_props)
            if condition == 'palm_cube_pair_disabled':
                for i in palm:
                    hand_props[i].filter |= EXCLUSION_BIT
                for shape in cube_props:
                    shape.filter |= EXCLUSION_BIT
                sim.gym.set_actor_rigid_shape_properties(env, hand, hand_props)
                sim.gym.set_actor_rigid_shape_properties(env, cube, cube_props)
            counts.append(len(palm))
    # Re-read every group after all writes so shared shape/material state cannot silently contaminate controls.
    for condition, indices in zip(conditions, layout):
        for j in indices:
            env = sim.envs[j]
            hand, cube, palm = properties(env)
            for i, shape in enumerate(sim.gym.get_actor_rigid_shape_properties(env, hand)):
                desired = 0. if i in palm and condition == 'palm_friction_zero' else expected
                assert abs(shape.friction - desired) < 1e-5
                assert bool(shape.filter & EXCLUSION_BIT) == (i in palm and condition == 'palm_cube_pair_disabled')
            for shape in sim.gym.get_actor_rigid_shape_properties(env, cube):
                assert abs(shape.friction - expected) < 1e-5
                assert bool(shape.filter & EXCLUSION_BIT) == (condition == 'palm_cube_pair_disabled')
    print('verified palm shape count', sorted(set(counts)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--radius-mm', type=float, required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    args.steps = 3000
    rows = compare(args, [0]*len(CONDITIONS), configure)
    for label, row in zip(CONDITIONS, rows):
        row['condition'] = label
    record = dict(n=args.n, seed=args.seed, radius_mm=args.radius_mm, seconds=60, rows=rows)
    (here/'run'/(args.out+'.json')).write_text(json.dumps(record, allow_nan=False))
    print([(r['condition'], sum(r['passed']), sum(r['drops'])) for r in rows], flush=True)
