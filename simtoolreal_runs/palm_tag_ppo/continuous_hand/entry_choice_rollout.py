"""Run matched 60s cube trials and read the selector only at the end of the initial hold."""
import argparse
import json
from common import Hand, here, np, score, spin_sim, torch
from isaacgym import gymtorch
from entry_choice import choose
from paired_handoff import verify_full_trace
from train_grasp_transition import GraspTransition


@torch.no_grad()
def run(args):
    root=here/'run'
    library=json.loads((root/'entry_library8.json').read_text())
    arms=library['names'].copy()
    model=None
    if args.selector:
        model=json.loads((root/args.selector).read_text())
        assert model['library']==library and model['train_seed']!=args.seed
        arms+=['chosen','shuffled']
    n=args.n
    assert n%2==0
    seeds=np.random.SeedSequence(args.seed).spawn(3)
    starts,lanes,shuffler=(np.random.default_rng(s) for s in seeds)
    offsets=starts.uniform(-.003,.003,(n,3))
    tilt=starts.permutation(np.arange(n))<n//2
    axes=starts.normal(size=(n,3))
    axes/=np.linalg.norm(axes,axis=1,keepdims=True)
    angle=tilt*starts.uniform(-5.,5.,n)
    half=np.deg2rad(angle)/2
    q=np.column_stack((axes*np.sin(half[:,None]),np.cos(half)))
    layout=lanes.permutation(n*len(arms)).reshape(len(arms),n)
    total=layout.size
    torch.manual_seed(args.seed)
    sim=spin_sim(total,3010)
    device=sim.root_states.device
    idx=torch.as_tensor(layout,device=device)
    ids=torch.arange(total,device=device)
    sim.reset_idx(ids)
    sim.root_states[idx,1,:3]=sim.cube_position+torch.as_tensor(offsets,device=device,dtype=torch.float32)
    sim.root_states[idx,1,3:7]=torch.as_tensor(q,device=device,dtype=torch.float32)
    sim.prev_cube_quat[:]=sim.root_states[:,1,3:7]
    initial=sim.prev_cube_quat.cpu().numpy().copy()
    actors=(ids*2+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(actors),total)
    sim.compute_observations()
    p=json.loads((root/'rhythm_a7.json').read_text())[0]['params']
    weights=np.asarray(library['weights'])
    hand=Hand(sim)
    live=torch.ones_like(ids,dtype=torch.bool)
    dropped=torch.zeros_like(live)
    invalid=torch.zeros_like(live)
    poses,delta=[],[]
    for t in range(3000):
        h=hand.read()
        if t==30:
            frames=h[:,[0,1,3]].cpu().numpy().copy()
            decision_live=live.cpu().numpy().copy()
            choices=np.empty(total,dtype=int)
            for g in range(3):
                choices[layout[g]]=g
            if model is not None:
                selected=choose(model,frames[layout[3]])
                choices[layout[3]]=selected
                choices[layout[4]]=shuffler.permutation(selected)
                print('conditional choice counts',np.bincount(selected,minlength=3),flush=True)
            ctrl=GraspTransition(np.tile(p,(total,1)),device,weights[choices])
        action=torch.zeros((total,7),device=device) if t<30 else ctrl(h)
        _,_,done,info=sim.step(action)
        dropped |= live & info['drop'].bool()
        invalid |= live & info['invalid'].bool()
        delta.append(torch.where(live,info['rotation_toward_goal'],0.).cpu().numpy().copy())
        live &= ~(done.bool()|info['invalid'].bool())
        poses.append(sim.root_states[:,1,:7].cpu().numpy().copy())
        if (t+1)%500==0:
            print('simulation steps',t+1,flush=True)
    pose=np.asarray(poses)
    metrics=score(np.asarray(delta),dropped.cpu().numpy(),invalid.cpu().numpy(),live.cpu().numpy())
    for start in range(0,total,128):
        sl=slice(start,start+128)
        verify_full_trace(pose[:,sl],sim.cube_position.cpu().numpy(),{k:np.asarray(v)[sl] for k,v in metrics.items()},initial[sl])
    np.savez_compressed(root/(args.out+'_trace.npz'),pose=pose,layout=layout,offsets=offsets,tilt=tilt,angle=angle,
                        initial_quats=initial,choices=choices,decision_frames=frames,decision_live=decision_live)
    report=dict(seed=args.seed,n=n,steps=3000,hold_s=.60,library=library,arms=arms,
                mode='validate' if model else 'fit',selector=args.selector,**metrics)
    (root/(args.out+'.json')).write_text(json.dumps(report,allow_nan=False))
    print('passes/drops',[(sum(np.asarray(metrics['passed'])[r]),sum(np.asarray(metrics['drops'])[r])) for r in layout],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--n',type=int,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--selector')
    parser.add_argument('--out',required=True)
    run(parser.parse_args())
