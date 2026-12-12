"""Test palm material at fixed cube and fingertip properties, under both frozen gaits."""
import argparse
import json
from common import here, np, torch
from matched_handoff import compare
from train_grasp_transition import CombinedTransition


ARMS = [(scale, adjust) for scale in (1., .5, 1.5) for adjust in (False, True)]


def run(args):
    root = here/'run'
    weights = json.loads((root/'transition_anchor5.json').read_text())['weights']
    pulse = json.loads((root/'pulse_selection6.json').read_text())['adjustment']
    materials = []

    def setup(sim, layout):
        base = float(sim.cfg['env']['friction'])
        for arm, (scale, _) in enumerate(ARMS):
            materials.append(scale*base)
            for lane in layout[arm]:
                env = sim.envs[lane]
                actor = sim.gym.find_actor_handle(env,'gmh15')
                palm = sim.gym.find_actor_rigid_body_handle(env,actor,'right_palm_link')
                assert palm >= 0
                span = sim.gym.get_actor_rigid_body_shape_indices(env,actor)[palm]
                assert span.count > 0
                shapes = sim.gym.get_actor_rigid_shape_properties(env,actor)
                for i in range(span.start,span.start+span.count):
                    assert abs(shapes[i].friction-base)<1e-5
                    shapes[i].friction=scale*base
                sim.gym.set_actor_rigid_shape_properties(env,actor,shapes)
        for arm, _ in enumerate(ARMS):
            for lane in layout[arm]:
                env = sim.envs[lane]
                actor = sim.gym.find_actor_handle(env,'gmh15')
                palm = sim.gym.find_actor_rigid_body_handle(env,actor,'right_palm_link')
                span = sim.gym.get_actor_rigid_body_shape_indices(env,actor)[palm]
                for i,s in enumerate(sim.gym.get_actor_rigid_shape_properties(env,actor)):
                    expected = materials[arm] if span.start <= i < span.start+span.count else base
                    assert abs(s.friction-expected)<1e-5
                cube = sim.gym.find_actor_handle(env,'cube')
                assert all(abs(s.friction-base)<1e-5 for s in sim.gym.get_actor_rigid_shape_properties(env,cube))
        print('palm material settings verified', materials, flush=True)

    def policy(params, device, layout):
        adjustments = np.zeros((len(params),len(pulse)))
        for arm, (_, adjust) in enumerate(ARMS):
            if adjust:
                adjustments[layout[arm]] = pulse
        gait = CombinedTransition(params,device,np.tile(weights,(len(params),1)),adjustments)
        tick = 0

        def command(obs):
            nonlocal tick
            tick += 1
            if tick <= 30:
                return torch.zeros((len(obs),7),device=device)
            return gait(obs)
        return command

    args.steps=3000
    rows=compare(args,[0]*len(ARMS),setup,policy)
    for row,(scale,adjust),material in zip(rows,ARMS,materials):
        row.update(hold_ticks=30,palm_scale=scale,palm_material=material,steady_adjustment=adjust)
    record=dict(seed=args.seed,n=args.n,radius_mm=args.radius_mm,steps=args.steps,rows=rows)
    (root/(args.out+'.json')).write_text(json.dumps(record,allow_nan=False))
    print([(r['palm_material'],r['steady_adjustment'],sum(r['passed']),sum(r['drops'])) for r in rows],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--radius-mm',type=float,required=True)
    run(p.parse_args())
