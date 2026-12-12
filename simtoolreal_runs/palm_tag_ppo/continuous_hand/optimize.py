"""Improve the hand actor with the signed rotation measured in physics (training reward only)."""
from common import *
from argparse import ArgumentParser
from torch.distributions import Normal
import json

def critic_state(sim,h,progress):
    cube=sim.root_states[:,1]
    return torch.cat((h[:,-1],(cube[:,:3]-sim.cube_position)*20,cube[:,3:7],
                      (cube[:,7:10]*3).clamp(-4,4),cube[:,10:13].clamp(-8,8)*.25,progress[:,None]),dim=1)

def run(args):
    torch.manual_seed(args.seed)
    n=args.n
    sim=spin_sim(n,1200)
    ids=torch.arange(n,device='cuda:0')
    sim.reset_idx(ids)
    sim.compute_observations()
    hand=Hand(sim)
    h=hand.read()
    m=SpinHand(not args.initial.startswith('enc')).cuda()
    m.load_state_dict(torch.load(here/'run'/(args.initial+'.pt')))
    v=nn.Sequential(nn.Linear(40,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,1)).cuda()
    op=torch.optim.Adam(m.parameters(),lr=args.lr)
    ov=torch.optim.Adam(v.parameters(),lr=.001)
    horizon=32
    progress=torch.zeros(n,device='cuda:0')
    steps=0
    outfile=here/'run'/(args.prefix+'.jsonl')
    for epoch in range(1,args.epochs+1):
        data=[]
        with torch.no_grad():
            for t in range(horizon):
                state=critic_state(sim,h,progress)
                mu=m(h)
                sd=args.noise
                dist=Normal(mu,sd)
                a=dist.sample()
                val=v(state).flatten()
                lp=dist.log_prob(a).sum(1)
                _,_,done,info=sim.step(a.clamp(-1,1))
                done=done.bool().clone()|info['invalid'].bool()
                delta=info['rotation_toward_goal'].nan_to_num()
                tips=(sim.contact_forces[:,sim.tip_indices].norm(dim=-1)>.05).any(1)
                rate=(delta/.02).clamp(-5,5)
                progress=.96*progress+.04*rate
                move=(sim.actions-sim.prev_actions).square().mean(1)
                reward=.15*rate + .12*progress.clamp(-2,2) - .025*move
                reward+=.04*tips.float()-.10*(progress<.14).float()
                reward-=10*info['drop'].float()
                data.append((h,state,a,lp,val,reward,done))
                if done.any():
                    dead=done.nonzero(as_tuple=True)[0]
                    sim.reset_idx(dead)
                    sim.compute_observations()
                    progress[dead]=0
                h=hand.read()
                if done.any():
                    # No previous attempt's history is exposed after a reset.
                    hand.force[dead]=0
                    fresh=hand_frame(sim,hand.force)[dead]
                    hand.frames[dead]=fresh[:,None]
                    h[dead]=fresh[:,None]
                steps+=n
            hv,sv,actions,lp,values,rews,ends=[torch.stack(col) for col in zip(*data)]
            last=v(critic_state(sim,h,progress)).flatten()
            gae=torch.zeros_like(last)
            adv=torch.empty_like(values)
            for t in reversed(range(horizon)):
                mask=(~ends[t]).float()
                gae=rews[t]+.992*mask*last-values[t]+.992*.95*mask*gae
                last=values[t]
                adv[t]=gae
            ret=(values+adv).flatten()
            adv=(adv.flatten()-adv.mean())/(adv.std()+1e-5)
            hflat,sflat=hv.flatten(0,1),sv.flatten(0,1)
            raw,lp=actions.flatten(0,1),lp.flatten()
        for it in range(3):
            for idx in torch.randperm(len(adv),device='cuda:0').split(2048):
                newlp=Normal(m(hflat[idx]),args.noise).log_prob(raw[idx]).sum(1)
                ratio=(newlp-lp[idx]).clamp(-12,12).exp()
                loss=-torch.minimum(ratio*adv[idx],ratio.clamp(.83,1.17)*adv[idx]).mean()
                op.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),.8)
                op.step()
                lv=(v(sflat[idx]).flatten()-ret[idx]).square().mean()
                ov.zero_grad()
                lv.backward()
                nn.utils.clip_grad_norm_(v.parameters(),2.)
                ov.step()
        if epoch%10==0:
            row=dict(epoch=epoch,steps=steps,reward=float(rews.mean()),terminations=int(ends.sum()))
            print(row,flush=True)
            with open(outfile,'a') as f:f.write(json.dumps(row)+'\n')
        if epoch%25==0:
            torch.save(m.state_dict(),here/'run'/(args.prefix+str(epoch)+'.pt'))
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--initial',required=True);p.add_argument('--prefix',required=True)
    p.add_argument('--seed',type=int,default=45382);p.add_argument('--n',type=int,default=384)
    p.add_argument('--epochs',type=int,default=220);p.add_argument('--lr',type=float,default=.00006)
    p.add_argument('--noise',type=float,default=.22)
    run(p.parse_args())
