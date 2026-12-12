"""Record the fused hand signal and independent cube motion for persistent-stall diagnostics."""
import argparse
import json
from common import Hand, here, np, score, spin_sim, torch
from isaacgym import gymtorch
from paired_handoff import verify_full_trace
from train_grasp_transition import GraspTransition


@torch.no_grad()
def run(args):
    root=here/'run'
    rng=np.random.default_rng(args.seed)
    offsets=rng.uniform(-.003,.003,(args.n,3))
    torch.manual_seed(args.seed)
    sim=spin_sim(args.n,3010)
    device=sim.root_states.device
    ids=torch.arange(args.n,device=device)
    sim.reset_idx(ids)
    sim.root_states[:,1,:3]=sim.cube_position+torch.as_tensor(offsets,device=device,dtype=torch.float32)
    actors=(2*ids+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(actors),args.n)
    sim.compute_observations()
    weights=json.loads((root/'entry_library8.json').read_text())['weights'][1]
    params=json.loads((root/'rhythm_a7.json').read_text())[0]['params']
    ctrl=GraspTransition(np.tile(params,(args.n,1)),device,np.tile(weights,(args.n,1)))
    hand=Hand(sim)
    live=torch.ones_like(ids,dtype=torch.bool)
    first_end=torch.full_like(ids,-1)
    drops=torch.zeros_like(live)
    invalid=torch.zeros_like(live)
    pose=np.empty((3000,args.n,7),np.float32)
    delta=np.empty((3000,args.n),np.float32)
    observed=np.empty((600,args.n,26),np.float32)
    for t in range(3000):
        h=hand.read()
        if t%5==0:
            observed[t//5]=h[:,-1].cpu().numpy()
        act=torch.zeros((args.n,7),device=device) if t<30 else ctrl(h)
        _,_,done,info=sim.step(act)
        delta[t]=torch.where(live,info['rotation_toward_goal'],0.).cpu().numpy()
        pose[t]=sim.root_states[:,1,:7].cpu().numpy()
        dropped=info['drop'].bool()
        bad=info['invalid'].bool()
        ended=done.bool()|bad
        drops |= live & dropped
        invalid |= live & bad
        first_end[live & ended]=t+1
        live &= ~ended
        if (t+1)%500==0:
            print('simulation steps',t+1,flush=True)
    metrics=score(delta,drops.cpu().numpy(),invalid.cpu().numpy(),live.cpu().numpy())
    for start in range(0,args.n,128):
        sl=slice(start,start+128)
        verify_full_trace(pose[:,sl],sim.cube_position.cpu().numpy(),{k:np.asarray(v)[sl] for k,v in metrics.items()})
    np.savez_compressed(root/(args.out+'.npz'),hand=observed,delta=delta,first_end=first_end.cpu().numpy(),
                        offsets=offsets,pose=pose,ticks=np.arange(0,3000,5),seed=args.seed,passed=metrics['passed'])
    print('trials,passed,drops',args.n,sum(metrics['passed']),sum(metrics['drops']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--out',required=True)
    run(p.parse_args())
