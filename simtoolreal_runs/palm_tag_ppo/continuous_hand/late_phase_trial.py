"""Randomize a phase-specific reference adjustment only after ten seconds of common control."""
import argparse
import json
from common import Hand, here, np, score, spin_sim, torch
from isaacgym import gymtorch
from paired_handoff import verify_full_trace
from smooth_wave_trial import phase_table
from train_grasp_transition import GraspTransition


def allocation(qualified,margin,rng):
    group=np.zeros(len(margin),int)
    pair=np.full(len(margin),-1,int)
    counter=0
    for status in (False,True):
        ids=np.flatnonzero(qualified==status)
        ids=ids[np.argsort(margin[ids],kind='stable')]
        pairs=ids[:len(ids)//2*2].reshape(-1,2)
        group[pairs[np.arange(len(pairs)),rng.integers(2,size=len(pairs))]]=1
        pair[pairs]=np.arange(counter,counter+len(pairs))[:,None]
        counter+=len(pairs)
        if len(ids)%2:
            group[ids[-1]]=rng.integers(2)
    return group,pair


@torch.no_grad()
def run(args):
    root=here/'run'
    rng,assignment=(np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(2))
    offsets=rng.uniform(-.003,.003,(args.n,3))
    torch.manual_seed(args.seed)
    sim=spin_sim(args.n,3010)
    device=sim.root_states.device
    ids=torch.arange(args.n,device=device)
    sim.reset_idx(ids)
    sim.root_states[:,1,:3]=sim.cube_position+torch.as_tensor(offsets,device=device,dtype=torch.float32)
    cube=(2*ids+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(cube),args.n)
    sim.compute_observations()
    weights=json.loads((root/'entry_library8.json').read_text())['weights'][1]
    params=json.loads((root/'rhythm_a7.json').read_text())[0]['params']
    def controller(n):
        return GraspTransition(np.tile(params,(n,1)),device,np.tile(weights,(n,1)))
    base=controller(args.n)
    hand=Hand(sim)
    live=torch.ones_like(ids,dtype=torch.bool)
    first_drop=torch.full_like(ids,-1)
    invalid=torch.zeros_like(live)
    pose=np.empty((3000,args.n,7),np.float32)
    delta=np.empty((3000,args.n),np.float32)
    for t in range(3000):
        h=hand.read()
        if t==500:
            cum=np.vstack((np.zeros(args.n),np.cumsum(np.rad2deg(delta[:t].astype(float)),axis=0)))
            margin=(cum[100:]-cum[:-100]).min(0)
            qualified=live.cpu().numpy() & (margin>=15.)
            group,pair=allocation(qualified,margin,assignment)
            lanes=[ids[torch.as_tensor(group==k,device=device)] for k in (0,1)]
            models=[controller(len(order)) for order in lanes]
            for order,model in zip(lanes,models):
                model.phase=base.phase[order].clone()
                model.adjusted=base.adjusted[order].clone()
                model.t=base.t
            wave=models[1].wave
            target=phase_table(wave,.18)
            print('qualified per arm',np.bincount(group[qualified],minlength=2),flush=True)
        if t<30:
            act=torch.zeros((args.n,7),device=device)
        elif t<500:
            act=base(h)
        else:
            act=torch.empty((args.n,7),device=device)
            if t<=550:
                models[1].wave=torch.lerp(wave,target,.5*(1-np.cos(np.pi*(t-500)/50)))
            for order,model in zip(lanes,models):
                act[order]=model(h[order])
            if t==500:
                torch.testing.assert_close(act,base(h),rtol=1.e-5,atol=2.e-5)
        _,_,done,info=sim.step(act)
        first_drop[live & info['drop'].bool()]=t+1
        invalid|=live & info['invalid'].bool()
        delta[t]=torch.where(live,info['rotation_toward_goal'],0.).cpu().numpy()
        live &= ~(done.bool()|info['invalid'].bool())
        pose[t]=sim.root_states[:,1,:7].cpu().numpy()
        if (t+1)%500==0:
            print('simulation steps',t+1,flush=True)
    ds=first_drop.cpu().numpy()
    metrics=score(delta,ds>=0,invalid.cpu().numpy(),live.cpu().numpy())
    for start in range(0,args.n,128):
        sl=slice(start,start+128)
        verify_full_trace(pose[:,sl],sim.cube_position.cpu().numpy(),{k:np.asarray(v)[sl] for k,v in metrics.items()})
    np.savez_compressed(root/(args.out+'_trace.npz'),pose=pose,offsets=offsets,rotation=delta)
    report=dict(seed=args.seed,n=args.n,qualified=qualified.tolist(),group=group.tolist(),pair=pair.tolist(),
                min2_at_10=margin.tolist(),drop_tick=ds.tolist(),**metrics)
    (root/(args.out+'.json')).write_text(json.dumps(report,allow_nan=False))
    print('60s passes',np.bincount(group[np.asarray(metrics['passed'])],minlength=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--out',required=True)
    run(p.parse_args())
