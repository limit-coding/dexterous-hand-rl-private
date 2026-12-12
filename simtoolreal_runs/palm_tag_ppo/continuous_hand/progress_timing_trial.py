"""Randomize a transient phase adjustment after a fused warning of low first-stroke progress."""
import argparse
import json
from common import Hand, here, np, score, spin_sim, torch
from isaacgym import gymtorch
from paired_handoff import verify_full_trace
from train_grasp_transition import GraspTransition
from warning_recovery import hand_risk


def assign_groups(risk, eligible, rng, count):
    ordered = np.flatnonzero(eligible)
    ordered = ordered[np.argsort(risk[ordered],kind='stable')]
    group = np.full(len(risk),-1,int)
    for start in range(0,len(ordered),count):
        block = ordered[start:start+count]
        group[block] = rng.permutation(count)[:len(block)]
    return group


def envelope(active_tick):
    fraction = np.clip((active_tick-50)/60.,0.,1.)
    return float(np.sin(np.pi*fraction)**2) if 0 < fraction < 1 else 0.


@torch.no_grad()
def run(args):
    root = here/'run'
    seeds = np.random.SeedSequence(args.seed).spawn(2)
    offsets = np.random.default_rng(seeds[0]).uniform(-.003,.003,(args.n,3))
    group_rng = np.random.default_rng(seeds[1])
    torch.manual_seed(args.seed)
    sim=spin_sim(args.n,args.steps+10)
    device=sim.root_states.device
    ids=torch.arange(args.n,device=device)
    sim.reset_idx(ids)
    sim.root_states[:,1,:3]=sim.cube_position+torch.as_tensor(offsets,dtype=torch.float32,device=device)
    cube=(2*ids+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(cube),len(ids))
    sim.compute_observations()
    read=lambda name: json.loads((root/name).read_text())
    fall_model=read('handoff_warning6.json')['models']['fusion']['model']
    slow_model=read('first_stroke_progress7.json')['model']
    options=[0.,.055,-.055] if args.frozen is None else [0.,args.frozen]
    assert len(set(options))==len(options)
    params=read('rhythm_a7.json')[0]['params']
    weights=read('transition_anchor5.json')['weights']
    ctrl=GraspTransition(np.tile(params,(args.n,1)),device,np.tile(weights,(args.n,1)))
    adjustment=torch.zeros(args.n,device=device)
    hand=Hand(sim)
    live=torch.ones_like(ids,dtype=torch.bool)
    first_drop=torch.full_like(ids,-1)
    invalid=torch.zeros_like(live)
    deltas, poses = [], []
    for t in range(args.steps):
        obs=hand.read()
        if t==80:
            frames=obs[:,[0,1,3]]
            fall=hand_risk(frames,fall_model).cpu().numpy()
            slow=hand_risk(frames,slow_model).cpu().numpy()
            live_at_decision=live.cpu().numpy().copy()
            flagged=live_at_decision & (fall<fall_model['threshold']) & (slow>=slow_model['threshold'])
            groups=assign_groups(slow,flagged,group_rng,len(options))
            for g,value in enumerate(options):
                adjustment[torch.as_tensor(groups==g,device=device)]=value
            print('randomized starts',[(groups==g).sum() for g in range(len(options))],flush=True)
        if 80<=t<=140:
            active=t-30
            ctrl.phase+=adjustment*(envelope(active)-envelope(active-1))
        action=torch.zeros((args.n,7),device=device) if t<30 else ctrl(obs)
        _,_,done,info=sim.step(action)
        first_drop[live & info['drop'].bool()]=t+1
        invalid |= live & info['invalid'].bool()
        deltas.append(torch.where(live,info['rotation_toward_goal'],0.).cpu().numpy().copy())
        live &= ~(done.bool()|info['invalid'].bool())
        poses.append(sim.root_states[:,1,:7].cpu().numpy().copy())
        if (t+1)%300==0:
            print('simulation steps',t+1,flush=True)
    delta=np.asarray(deltas)
    pose=np.asarray(poses)
    drops=first_drop.cpu().numpy()
    if args.steps==3000:
        metrics=score(delta,drops>=0,invalid.cpu().numpy(),live.cpu().numpy())
        for start in range(0,args.n,128):
            sl=slice(start,start+128)
            verify_full_trace(pose[:,sl],sim.cube_position.cpu().numpy(),{k:np.asarray(v)[sl] for k,v in metrics.items()})
    else:
        cum=np.vstack((np.zeros(args.n),np.cumsum(delta,axis=0,dtype=float)))
        min2=np.rad2deg(cum[100:]-cum[:-100]).min(0)
        turns=cum[-1]/(2*np.pi)
        passed=live.cpu().numpy() & (turns>=args.steps*.002) & (min2>=15.)
        metrics=dict(passed=passed.tolist(),min2=min2.tolist(),turns=turns.tolist(),drops=(drops>=0).tolist())
    passed=np.asarray(metrics['passed'])
    rows=[]
    for g,value in enumerate(options):
        keep=groups==g
        rows.append(dict(phase_cycles=value,n=int(keep.sum()),passed=int(passed[keep].sum()),
                         drops=int((drops[keep]>=0).sum())))
    record=dict(seed=args.seed,steps=args.steps,rows=rows,group=groups.tolist(),fall_risk=fall.tolist(),
                slow_risk=slow.tolist(),live_at_decision=live_at_decision.tolist(),drop_tick=drops.tolist(),**metrics)
    np.savez_compressed(root/(args.out+'_trace.npz'),pose=pose,offsets=offsets)
    (root/(args.out+'.json')).write_text(json.dumps(record,allow_nan=False))
    print(rows,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--steps',type=int,choices=(300,3000),required=True)
    p.add_argument('--frozen',type=float)
    p.add_argument('--out',required=True)
    run(p.parse_args())
