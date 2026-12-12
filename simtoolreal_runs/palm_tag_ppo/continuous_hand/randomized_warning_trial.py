"""Assign the frozen correction after observing actual risk, matched on risk within warning strata."""
import argparse
import json
from common import here, Hand, np, score, spin_sim, torch
from isaacgym import gymtorch
from paired_handoff import verify_full_trace
from warning_recovery import Recovery, hand_risk


def assign(risk,warning,live,rng):
    assignment=np.zeros(len(risk),bool)
    pair=np.full(len(risk),-1,int)
    first=0
    for status in (False,True):
        eligible=np.flatnonzero(live & (warning==status))
        ordered=eligible[np.argsort(risk[eligible],kind='stable')]
        matched=ordered[:2*(len(ordered)//2)].reshape(-1,2)
        flip=rng.integers(2,size=len(matched))
        assignment[matched[np.arange(len(matched)),flip]]=True
        pair[matched]=np.arange(first,first+len(matched))[:,None]
        first+=len(matched)
        if len(ordered)%2:
            assignment[ordered[-1]]=bool(rng.integers(2))
    return assignment,pair


@torch.no_grad()
def run(seed,n,out):
    root=here/'run'
    start_rng,assign_rng=[np.random.default_rng(v) for v in np.random.SeedSequence(seed).spawn(2)]
    offsets=start_rng.uniform(-.003,.003,(n,3))
    torch.manual_seed(seed)
    sim=spin_sim(n,3010)
    device=sim.root_states.device
    ids=torch.arange(n,device=device)
    sim.reset_idx(ids)
    sim.root_states[:,1,:3]=sim.cube_position+torch.as_tensor(offsets,dtype=torch.float32,device=device)
    ci=(2*ids+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(ci),n)
    sim.compute_observations()
    w=json.loads((root/'transition_anchor5.json').read_text())['weights']
    p=json.loads((root/'rhythm_a7.json').read_text())[0]['params']
    model=json.loads((root/'handoff_warning6.json').read_text())['models']['fusion']['model']
    pulse=json.loads((root/'fusion_warning_fit6.json').read_text())['selected']
    ctrl=Recovery(np.tile(p,(n,1)),device,np.tile(w,(n,1)),np.tile(pulse,(n,1)))
    hand=Hand(sim)
    live=torch.ones_like(ids,dtype=torch.bool)
    invalid=torch.zeros_like(live)
    firstdrop=torch.full_like(ids,-1)
    deltas,poses=[],[]
    for t in range(3000):
        h=hand.read()
        if t==80:
            risk=hand_risk(h[:,[0,1,3]],model).cpu().numpy()
            eligible=live.cpu().numpy().copy()
            warning=risk>=model['threshold']
            treatment,pair=assign(risk,warning,eligible,assign_rng)
            ctrl.alarm=torch.as_tensor(treatment,device=device)
            print('random assignment counts',[(int((eligible&(warning==a)&~treatment).sum()),
                                              int((eligible&(warning==a)&treatment).sum())) for a in (False,True)],flush=True)
        act=torch.zeros((n,7),device=device) if t<30 else ctrl(h)
        _,_,done,info=sim.step(act)
        firstdrop[live & info['drop'].bool()]=t+1
        invalid|=live & info['invalid'].bool()
        deltas.append(torch.where(live,info['rotation_toward_goal'],0.).cpu().numpy().copy())
        live &= ~(done.bool()|info['invalid'].bool())
        poses.append(sim.root_states[:,1,:7].cpu().numpy().copy())
        if (t+1)%500==0:
            print('simulation steps',t+1,flush=True)
    pose=np.asarray(poses)
    drops=firstdrop.cpu().numpy()
    metrics=score(np.asarray(deltas),drops>=0,invalid.cpu().numpy(),live.cpu().numpy())
    for start in range(0,n,128):
        sl=slice(start,start+128)
        verify_full_trace(pose[:,sl],sim.cube_position.cpu().numpy(),{k:np.asarray(v)[sl] for k,v in metrics.items()})
    np.savez_compressed(root/(out+'_trace.npz'),pose=pose,offsets=offsets)
    results=dict(seed=seed,n=n,eligible=eligible.tolist(),warning=warning.tolist(),risk=risk.tolist(),
                 treatment=treatment.tolist(),pair=pair.tolist(),drop_tick=drops.tolist(),pulse=pulse,**metrics)
    (root/(out+'.json')).write_text(json.dumps(results,allow_nan=False))
    for alarm in (False,True):
        for tx in (False,True):
            keep=eligible & (warning==alarm) & (treatment==tx)
            print('alarm,tx,n,pass,fall',alarm,tx,int(keep.sum()),int(np.array(metrics['passed'])[keep].sum()),int((drops[keep]>0).sum()),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--n',type=int,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    run(args.seed,args.n,args.out)
