"""A tactile residual policy adjusts the teacher-derived stroke every 80 ms."""
from common import *
from torch.distributions import Normal
from argparse import ArgumentParser
import json

class StrokeController:
    def __init__(self,params,n,device):
        d=np.load(here/'rhythm.npz')
        self.wave=torch.as_tensor(d['gait'],device=device)
        self.center=self.wave.mean(0)
        self.start=torch.as_tensor(d['start'],device=device)
        self.p=torch.tensor(params,dtype=torch.float32,device=device)
        self.age=torch.zeros(n,dtype=torch.long,device=device)
        self.phase=torch.full((n,),float(params[8]),device=device)
        self.res=torch.zeros(n,5,device=device)
        self.model=nn.Sequential(nn.Linear(26*4+3,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,5),nn.Tanh()).to(device)
        nn.init.zeros_(self.model[-2].weight);nn.init.zeros_(self.model[-2].bias)
        self.scale=torch.tensor([.09,.075,.10,.05,.16],device=device)
        self.order=[1,2,5,3]
    def observe(self,h):
        ph=self.phase*2*math.pi
        return torch.cat((h.flatten(1),ph.sin()[:,None],ph.cos()[:,None],self.age.clamp(max=300)[:,None]/150.-1),dim=1)
    def reset(self,ids):
        self.age[ids]=0;self.phase[ids]=self.p[8];self.res[ids]=0
    def command(self,h):
        p=self.p
        phase=self.phase[:,None].expand(-1,7).clone()
        phase[:,5]+=p[5]
        z=phase.remainder(1)*len(self.wave);i=z.long()
        j=torch.arange(7,device=h.device)[None,:]
        wave=torch.lerp(self.wave[i,j],self.wave[(i+1)%len(self.wave),j],z-i)
        target=self.center+(wave-self.center)*p[1]
        target[:,2]+=p[2];target[:,5]+=p[3];target[:,3]+=p[4]
        motor=(h[:,-1,7:14]+1)/2
        enc=(h[:,-1,:7]+1)/2
        target+=p[6]*(motor-enc).clamp(-.09,.09)
        m=self.res*self.scale
        target[:,self.order]+=m[:,:4]
        blend=((self.age*.02-p[7])/.4).clamp(0,1)
        desired=torch.lerp(self.start[(self.age+1).clamp(max=len(self.start)-1)],target,blend[:,None])
        self.phase+=(self.age*.02>=p[7])*.02*(p[0]+m[:,4])
        self.age+=1
        return ((desired.clamp(0,1)-motor)/.025).clamp(-1,1)

def state(sim,obs,recent):
    cube=sim.root_states[:,1]
    return torch.cat((obs,(cube[:,:3]-sim.cube_position)*25,cube[:,3:7],cube[:,10:13].clamp(-8,8)*.25,recent[:,None]),dim=1)

def run(args):
    torch.manual_seed(args.seed)
    n=args.n
    sim=spin_sim(n,3020)
    device='cuda:0'
    ids=torch.arange(n,device=device)
    sim.reset_idx(ids);sim.compute_observations()
    spec=json.loads((here/'run'/args.parent).read_text())[0]['params']
    c=StrokeController(spec,n,device)
    if args.resume:
        c.model.load_state_dict(torch.load(here/'run'/(args.resume+'.pt')))
    out=here/'run'
    (out/(args.prefix+'_params.json')).write_text(json.dumps(spec))
    critic=nn.Sequential(nn.Linear(118,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,1)).cuda()
    op=torch.optim.Adam(c.model.parameters(),lr=args.lr)
    ov=torch.optim.Adam(critic.parameters(),lr=.001)
    hand=Hand(sim)
    h=hand.read()
    window=torch.zeros(100,n,device=device);recent=torch.zeros(n,device=device)
    cursor=0
    for epoch in range(1,args.epochs+1):
        train=[]
        failures=0
        with torch.no_grad():
            for k in range(16):
                obs=c.observe(h)
                st=state(sim,obs,recent)
                mean=c.model(obs)
                dist=Normal(mean,args.noise)
                raw=dist.sample()
                c.res=raw.clamp(-1,1)
                reward=torch.zeros(n,device=device)
                finished=torch.zeros(n,dtype=torch.bool,device=device)
                for sub in range(4):
                    _,_,done,info=sim.step(c.command(h))
                    dq=info['rotation_toward_goal'].nan_to_num()
                    recent+=dq-window[cursor]
                    window[cursor]=dq
                    cursor=(cursor+1)%100
                    stalled=(c.age>=100)&(recent<math.radians(min(25,-5+epoch*.25)))
                    ended=done.bool()|info['invalid'].bool()|stalled
                    reward+=torch.where(~finished,.20+.18*(dq/.02).clamp(-4,4)+.08*recent.clamp(-1,2),0.)
                    reward-= (~finished)*(6*ended.float()+6*info['drop'].float())
                    finished|=ended
                    h=hand.read()
                if finished.any():
                    dead=finished.nonzero(as_tuple=True)[0]
                    sim.reset_idx(dead);sim.compute_observations()
                    window[:,dead]=0;recent[dead]=0
                    c.reset(dead)
                    hand.force[dead]=0
                    fresh=hand_frame(sim,hand.force)[dead]
                    hand.frames[dead]=fresh[:,None];h[dead]=fresh[:,None]
                    failures+=len(dead)
                train.append((obs,st,raw,dist.log_prob(raw).sum(1),critic(st).flatten(),reward,finished))
            x,st,a,lp,v,r,d=[torch.stack(col) for col in zip(*train)]
            last=critic(state(sim,c.observe(h),recent)).flatten()
            adv=torch.zeros_like(v);prior=torch.zeros_like(last)
            for k in reversed(range(len(train))):
                alive=(~d[k]).float()
                prior=r[k]+.99*alive*last-v[k]+.99*.94*alive*prior
                last=v[k];adv[k]=prior
            ret=(adv+v).flatten()
            adv=(adv.flatten()-adv.mean())/(adv.std()+1e-5)
            x=x.flatten(0,1);st=st.flatten(0,1);a=a.flatten(0,1);lp=lp.flatten()
        for _ in range(4):
            for i in torch.randperm(len(adv),device=device).split(1024):
                ratio=(Normal(c.model(x[i]),args.noise).log_prob(a[i]).sum(1)-lp[i]).clamp(-12,12).exp()
                loss=-torch.minimum(ratio*adv[i],ratio.clamp(.84,1.16)*adv[i]).mean()
                op.zero_grad();loss.backward();nn.utils.clip_grad_norm_(c.model.parameters(),.8);op.step()
                loss=(critic(st[i]).flatten()-ret[i]).square().mean()
                ov.zero_grad();loss.backward();nn.utils.clip_grad_norm_(critic.parameters(),2.);ov.step()
        if epoch%5==0:print('epoch',epoch,'reward',float(r.mean()),'terminations',failures,flush=True)
        if epoch%15==0:torch.save(c.model.state_dict(),out/(args.prefix+str(epoch)+'.pt'))
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--parent',required=True);p.add_argument('--resume')
    p.add_argument('--n',type=int,default=320);p.add_argument('--epochs',type=int,default=180)
    p.add_argument('--lr',type=float,default=.00015);p.add_argument('--noise',type=float,default=.28)
    p.add_argument('--seed',type=int,default=819427);p.add_argument('--prefix',default='adaptive')
    run(p.parse_args())
