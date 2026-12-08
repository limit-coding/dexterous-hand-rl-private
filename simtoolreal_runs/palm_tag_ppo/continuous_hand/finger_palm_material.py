"""Vary distal finger and palm material independently without changing the object or collisions."""
import argparse
import json
from common import here, np, torch
from matched_handoff import compare
from train_grasp_transition import GraspTransition


MATERIALS=((.8,.8),(.4,.8),(.8,.4),(.4,.4))


def configure(sim,layout):
    baseline=float(sim.cfg['env']['friction'])
    assert abs(baseline-.8)<1.e-5
    saved=[]
    for ids,(tip_value,palm_value) in zip(layout,MATERIALS):
        for lane in ids:
            env=sim.envs[lane]
            actor=sim.gym.find_actor_handle(env,'gmh15')
            body_names=sim.gym.get_actor_rigid_body_names(env,actor)
            distal=[i for i,name in enumerate(body_names) if name in
                    [f'right_{finger}_link_2' for finger in ('thumb','index','middle','ring','pinky')]]
            assert sorted(distal)==sorted(sim.tip_indices) and len(distal)==5
            palm=body_names.index('right_palm_link')
            spans=sim.gym.get_actor_rigid_body_shape_indices(env,actor)
            props=sim.gym.get_actor_rigid_shape_properties(env,actor)
            expected=np.full(len(props),baseline)
            for i in [palm,*distal]:
                span=spans[i]
                assert span.count>0
                expected[span.start:span.start+span.count]=palm_value if i==palm else tip_value
            for shape,want in zip(props,expected):
                assert abs(shape.friction-baseline)<1.e-5
                shape.friction=float(want)
            sim.gym.set_actor_rigid_shape_properties(env,actor,props)
            saved.append((env,actor,expected))
    for env,actor,expected in saved:
        shapes=sim.gym.get_actor_rigid_shape_properties(env,actor)
        np.testing.assert_allclose([s.friction for s in shapes],expected,atol=1.e-5,rtol=0)
        cube=sim.gym.find_actor_handle(env,'cube')
        assert all(abs(s.friction-baseline)<1.e-5 for s in sim.gym.get_actor_rigid_shape_properties(env,cube))
    print('verified all distal, palm, remaining finger and cube materials in',len(saved),'environments',flush=True)


def settled_policy(weights):
    def policy(params,device,layout):
        gait=GraspTransition(params,device,np.tile(weights,(len(params),1)))
        tick=0
        def command(obs):
            nonlocal tick
            tick+=1
            if tick<=30:
                return torch.zeros((len(obs),7),device=device)
            return gait(obs)
        return command
    return policy


def run(args):
    root=here/'run'
    weights=json.loads((root/'entry_library8.json').read_text())['weights'][1]
    args.steps=3000
    rows=compare(args,[0]*len(MATERIALS),configure,settled_policy(weights))
    for row,(tip,palm) in zip(rows,MATERIALS):
        row.update(tip_material=tip,palm_material=palm,hold_ticks=30)
    report=dict(seed=args.seed,n=args.n,radius_mm=args.radius_mm,rows=rows,weights=weights)
    (root/(args.out+'.json')).write_text(json.dumps(report,allow_nan=False))
    print([(r['tip_material'],r['palm_material'],sum(r['passed']),sum(r['drops'])) for r in rows],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--radius-mm',type=float,required=True)
    p.add_argument('--out',required=True)
    run(p.parse_args())
