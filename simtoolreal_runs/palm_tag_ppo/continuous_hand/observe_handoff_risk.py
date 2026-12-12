"""Record hand-only signals before the first periodic handoff and independently observe subsequent falls."""
import argparse
import json
from common import Hand, here, np, spin_sim, torch
from isaacgym import gymtorch
from train_grasp_transition import GraspTransition


@torch.no_grad()
def run(args):
    rng=np.random.default_rng(args.seed)
    n=args.n
    offsets=rng.uniform(-.003,.003,(n,3))
    torch.manual_seed(args.seed)
    sim=spin_sim(n,210)
    device=sim.root_states.device
    ids=torch.arange(n,device=device)
    sim.reset_idx(ids)
    sim.root_states[:,1,:3]=sim.cube_position+torch.as_tensor(offsets,dtype=torch.float32,device=device)
    cube=(2*ids+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(cube),n)
    sim.compute_observations()
    params=json.loads((here/'run/rhythm_a7.json').read_text())[0]['params']
    w=json.loads((here/'run/transition_anchor5.json').read_text())['weights']
    ctrl=GraspTransition(np.tile(params,(n,1)),device,np.tile(w,(n,1)))
    hand=Hand(sim)
    frames, poses=[],[]
    first=torch.full_like(ids,-1)
    first_invalid=first.clone()
    live=torch.ones_like(ids,dtype=torch.bool)
    for t in range(200):
        obs=hand.read()
        if t % 5 == 0:
            frames.append(obs[:,-1].cpu().numpy().copy())
        act=torch.zeros((n,7),device=device) if t<30 else ctrl(obs)
        _,_,done,info=sim.step(act)
        first[live & info['drop'].bool()]=t+1
        first_invalid[live & info['invalid'].bool()]=t+1
        live &= ~(done.bool()|info['invalid'].bool())
        poses.append(sim.root_states[:,1,:7].cpu().numpy().copy())
    pose=np.asarray(poses)
    escaped=(np.linalg.norm(pose[:,:,:3]-sim.cube_position.cpu().numpy(),axis=2)>.11)|(pose[:,:,2]<.18)
    drops=first.cpu().numpy()
    assert np.array_equal(drops,np.where(escaped.any(0),escaped.argmax(0)+1,-1))
    np.savez_compressed(here/'run'/(args.out+'.npz'),hand=np.asarray(frames),sample_ticks=np.arange(0,200,5),
                        poses=pose,offsets=offsets,drop_tick=drops,invalid_tick=first_invalid.cpu().numpy(),
                        weights=w,seed=args.seed)
    print('n, dropped by 4s',n,int((drops>0).sum()),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',required=True)
    run(p.parse_args())
