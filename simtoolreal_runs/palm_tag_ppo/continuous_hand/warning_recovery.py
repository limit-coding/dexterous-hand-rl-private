"""Fit a bounded corrective pulse only on hand-based warnings; compare at shared starts."""
import argparse
import json
from common import here, Hand, np, score, spin_sim, torch
from isaacgym import gymtorch
from train_grasp_transition import GraspTransition
from paired_handoff import verify_full_trace


def hand_risk(frames, warning):
    last=frames[:,-1]
    error=(last[:,7:14]-last[:,:7])*.5
    delta=(last[:,:7]-frames[:,0,:7])*.5
    force=frames[:,:,-5:]
    x=torch.cat((last[:,:7],error,delta,force.mean(1),force[:,-1]-force[:,0]),1)
    def value(key):
        return torch.as_tensor(warning[key],device=frames.device,dtype=frames.dtype)
    return torch.sigmoid(((x-value('mean'))/value('scale')).clamp(-5.,5.)@value('weight')+value('bias'))


class Recovery(GraspTransition):
    def __init__(self,params,device,transition,pulses):
        super().__init__(params,device,transition)
        self.pulses=torch.as_tensor(pulses,dtype=torch.float32,device=device)
        self.alarm=torch.zeros(len(params),dtype=torch.bool,device=device)

    def reference(self,history):
        active_s=self.t*.02
        ref=super().reference(history)
        if 1. < active_s < 2.2:
            envelope=min(1.,(active_s-1.)/.2,(2.2-active_s)/.5)
            ref=(ref+envelope*self.alarm[:,None]*self.pulses).clamp(0.,1.)
        return ref


def candidates(args, root):
    zero=np.zeros(7)
    if args.frozen:
        chosen=json.loads((root/args.frozen).read_text())['selected']
        return np.vstack((zero,chosen,chosen,chosen)) if args.trigger_controls else np.vstack((zero,chosen))
    # Search with a separate RNG so increasing the number of candidates never changes the list of starts.
    rng=np.random.default_rng(421973)
    draws=rng.uniform(-.085,.085,(15,7))
    # Include three physically interpretable single- or two-digit controls alongside joint exploration.
    draws[:3]=0.
    draws[0,2]=.06
    draws[1,5]=.06
    draws[2,[2,5]]=.05
    return np.vstack((zero,draws))


@torch.no_grad()
def run(args):
    root=here/'run'
    pool=candidates(args,root)
    n=args.n
    total=len(pool)*n
    triggers = ('off','warning','shuffled','always') if args.trigger_controls else ('warning',)*len(pool)
    assert len(triggers) == len(pool)
    rng=np.random.default_rng(args.seed)
    offsets=rng.uniform(-.003,.003,(n,3))
    layout=rng.permutation(total).reshape(len(pool),n)
    torch.manual_seed(args.seed)
    sim=spin_sim(total,args.steps+10)
    device=sim.root_states.device
    idx=torch.as_tensor(layout,device=device)
    ids=torch.arange(total,device=device)
    sim.reset_idx(ids)
    sim.root_states[idx,1,:3]=sim.cube_position+torch.as_tensor(offsets,dtype=torch.float32,device=device)
    ci=(2*ids+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(ci),total)
    sim.compute_observations()
    p=json.loads((root/'rhythm_a7.json').read_text())[0]['params']
    w=json.loads((root/'transition_anchor5.json').read_text())['weights']
    warning=json.loads((root/'handoff_warning6.json').read_text())['models']['fusion']['model']
    perturb=np.empty((total,7))
    perturb[layout]=pool[:,None]
    ctrl=Recovery(np.tile(p,(total,1)),device,np.tile(w,(total,1)),perturb)
    hand=Hand(sim)
    live=torch.ones_like(ids,dtype=torch.bool)
    first_drop=torch.full_like(ids,-1)
    invalid=torch.zeros_like(live)
    deltas,poses=[],[]
    for t in range(args.steps):
        h=hand.read()
        if t==80:
            prob=hand_risk(h[:,[0,1,3]],warning)
            detected=(prob>=warning['threshold']) & live
            ctrl.alarm=detected.clone()
            if args.trigger_controls:
                ctrl.alarm[idx[0]]=False
                # Spread the same number of pulses over random live trials within the sham arm.
                sham=idx[2][live[idx[2]]]
                random_order=torch.as_tensor(rng.permutation(len(sham)),device=device)
                ctrl.alarm[sham]=detected[sham[random_order]]
                assert ctrl.alarm[sham].sum()==detected[sham].sum()
                ctrl.alarm[idx[3]]=live[idx[3]]
            raw=h[:,[0,1,3]].cpu().numpy().copy()
        action=torch.zeros((total,7),device=device) if t<30 else ctrl(h)
        _,_,done,info=sim.step(action)
        first_drop[live & info['drop'].bool()]=t+1
        invalid |= live & info['invalid'].bool()
        deltas.append(torch.where(live,info['rotation_toward_goal'],0.).cpu().numpy().copy())
        live &= ~(done.bool()|info['invalid'].bool())
        if args.steps==3000:
            poses.append(sim.root_states[:,1,:7].cpu().numpy().copy())
        if (t+1)%300==0:
            print('simulation steps',t+1,flush=True)
    # Verify the online alarm against the fitting implementation's feature order and transforms.
    from scipy.special import expit
    last=raw[:,-1]
    x=np.column_stack((last[:,:7],(last[:,7:14]-last[:,:7])*.5,(last[:,:7]-raw[:,0,:7])*.5,
                       raw[:,:,-5:].mean(1),last[:,-5:]-raw[:,0,-5:]))
    offline=expit(np.clip((x-warning['mean'])/warning['scale'],-5,5)@warning['weight']+warning['bias'])
    np.testing.assert_allclose(offline,prob.cpu().numpy(),atol=2e-5)
    delta=np.asarray(deltas)
    dropped=(first_drop>=0).cpu().numpy()
    if poses:
        pose=np.asarray(poses)
        metrics=score(delta,dropped,invalid.cpu().numpy(),live.cpu().numpy())
        verify_full_trace(pose,sim.cube_position.cpu().numpy(),metrics)
        np.savez_compressed(root/(args.out+'_trace.npz'),pose=pose,layout=layout,offsets=offsets)
    else:
        cum=np.vstack((np.zeros(total),delta.cumsum(0,dtype=float)))
        turns=cum[-1]/(2*np.pi)
        min2=np.rad2deg(cum[100:]-cum[:-100]).min(0)
        metrics=dict(passed=live.cpu().numpy()&(turns>=args.steps*.002)&(min2>=15),
                     drops=dropped,turns=turns,min2=min2)
    rows=[]
    for adjustment,order,trigger in zip(pool,layout,triggers):
        stats={k:np.asarray(v)[order].tolist() for k,v in metrics.items()}
        rows.append(dict(pulse=adjustment.tolist(),trigger=trigger,alarms=detected.cpu().numpy()[order].tolist(),
                         applied=(ctrl.alarm.cpu().numpy()[order] & bool(np.any(adjustment))).tolist(),
                         drop_tick=first_drop.cpu().numpy()[order].tolist(),**stats))
    base=rows[0]
    def quality(r):
        # More sustained turns and fewer falls have equal absolute weight.
        return (sum(r['passed'])-sum(r['drops']),sum(r['passed']),np.median(r['min2']))
    best=max(rows[1:],key=quality)
    out=dict(seed=args.seed,n=n,steps=args.steps,radius_mm=3.,hold_s=.6,selected=best['pulse'],rows=rows)
    (root/(args.out+'.json')).write_text(json.dumps(out,allow_nan=False))
    print('base / selected',[(sum(r['passed']),sum(r['drops'])) for r in (base,best)],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',choices=(300,600,3000),type=int,required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--trigger-controls',action='store_true')
    p.add_argument('--frozen')
    run(p.parse_args())
