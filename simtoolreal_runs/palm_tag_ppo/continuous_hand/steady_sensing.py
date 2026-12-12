"""Record the fused hand signal and independent cube motion for persistent-stall diagnostics."""
import argparse
import json
from common import Hand, here, np, spin_sim, torch
from isaacgym import gymtorch
from train_grasp_transition import GraspTransition


@torch.no_grad()
def run(args):
    root=here/'run'
    rng=np.random.default_rng(args.seed)
    offsets=rng.uniform(-.003,.003,(args.n,3))
    torch.manual_seed(args.seed)
    steps=args.seconds*50
    sim=spin_sim(args.n,steps+10)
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
    first_drop=torch.full_like(ids,-1)
    first_invalid=first_drop.clone()
    drops=torch.zeros_like(live)
    pose=np.empty((steps,args.n,7),np.float32)
    delta=np.empty((steps,args.n),np.float32)
    observed=np.empty((steps//5,args.n,26),np.float32)
    for t in range(steps):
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
        first_drop[live & dropped]=t+1
        first_invalid[live & bad]=t+1
        drops |= live & dropped
        first_end[live & ended]=t+1
        live &= ~ended
        if (t+1)%500==0:
            print('simulation steps',t+1,flush=True)
    from endurance_trial import measure, verify
    end,drop,invalid_step=(v.cpu().numpy() for v in (first_end,first_drop,first_invalid))
    passed=np.ones(args.n,dtype=bool)
    minutes=[]
    for stop in range(3000,steps+1,3000):
        ended,escaped,bad=(np.where((v>=0)&(v<=stop),v,-1) for v in (end,drop,invalid_step))
        metric=measure(delta[:stop],ended,escaped,bad)
        passed &= np.asarray(metric['passed'])
        minutes.append(passed.copy())
        for start in range(0,args.n,64):
            sl=slice(start,start+64)
            dx=verify(pose[:stop,sl],delta[:stop,sl],escaped[sl],sim.cube_position.cpu().numpy())
            check=measure(dx,ended[sl],escaped[sl],bad[sl])
            np.testing.assert_array_equal(np.asarray(metric['passed'])[sl],check['passed'])
    np.savez_compressed(root/(args.out+'.npz'),hand=observed,delta=delta,first_end=end,
                        first_drop=drop,offsets=offsets,pose=pose,ticks=np.arange(0,steps,5),
                        seed=args.seed,passed=passed,minute_passed=np.asarray(minutes))
    print('trials,passed,drops',args.n,int(passed.sum()),int(drops.sum()),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seconds',type=int,choices=(60,180),default=60)
    p.add_argument('--out',required=True)
    run(p.parse_args())
