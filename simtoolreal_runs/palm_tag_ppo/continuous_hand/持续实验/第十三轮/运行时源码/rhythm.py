"""Teacher-derived periodic motor reference with encoder tracking, trained by simulated rollouts."""
from common import *
import json
import argparse

class Rhythm:
    def __init__(self,params,device):
        data=np.load(here/'rhythm.npz')
        self.wave=torch.as_tensor(data['gait'],device=device)
        self.center=self.wave.mean(0)
        self.start=torch.as_tensor(data['start'],device=device)
        self.p=torch.as_tensor(np.asarray(params),dtype=torch.float32,device=device)
        self.phase=self.p[:,8].clone()
        self.t=0

    def entry_blend(self,history):
        return ((self.t*.02-self.p[:,7])/.4).clamp(0,1)

    def reference(self,h):
        # Frequency, amplitude, two mean targets, support-finger mean, relative thumb
        # timing, encoder correction, initial gait start time, and initial phase.
        p=self.p
        idx=self.phase[:,None].expand(-1,7).clone()
        idx[:,5]+=p[:,5]
        idx=idx.remainder(1.)*len(self.wave)
        i=idx.long()
        j=torch.arange(7,device=h.device)[None,:]
        wave=torch.lerp(self.wave[i,j],self.wave[(i+1)%len(self.wave),j],idx-i)
        target=self.center+(wave-self.center)*p[:,1:2]
        target[:,2]+=p[:,2];target[:,5]+=p[:,3];target[:,3]+=p[:,4]
        motor=(h[:,-1,7:14]+1)/2
        encoder=(h[:,-1,:7]+1)/2
        target+=p[:,6:7]*(motor-encoder).clamp(-.09,.09)
        blend=self.entry_blend(h)
        desired=torch.lerp(self.start[min(self.t+1,len(self.start)-1)].expand_as(target),target,blend[:,None])
        self.phase+=(self.t*.02>=p[:,7])*.02*p[:,0]
        self.t+=1
        return desired.clamp(0,1)

    def __call__(self,h):
        motor=(h[:,-1,7:14]+1)/2
        return ((self.reference(h)-motor)/.025).clamp(-1,1)


def candidates(num,seed):
    rng=np.random.default_rng(seed)
    nominal=np.array([1.47,1.,0.,0.,0.,0.,.12,1.6,0.])
    return np.vstack([nominal,rng.uniform([.9,.85,-.065,-.085,-.055,-.13,.02,.9,0],
                                        [1.65,1.3,.065,.085,.055,.13,.5,2.3,1],(num-1,9))])

@torch.no_grad()
def search(args):
    params=candidates(args.variants,args.seed)
    n=args.n
    sim=spin_sim(len(params)*n,args.steps+5)
    ids=torch.arange(sim.num_envs,device='cuda:0')
    sim.reset_idx(ids)
    sim.compute_observations()
    policy=Rhythm(np.repeat(params,n,axis=0),'cuda:0')
    hand=Hand(sim)
    live=torch.ones_like(ids,dtype=torch.bool)
    delta=[]
    for t in range(args.steps):
        a=policy(hand.read())
        _,_,done,info=sim.step(a)
        delta.append(torch.where(live,info['rotation_toward_goal'],0.).cpu().numpy().copy())
        live &= ~(done.bool()|info['invalid'].bool())
        if (t+1)%500==0:print('steps',t+1,flush=True)
    cum=np.concatenate([np.zeros((1,sim.num_envs)),np.array(delta).cumsum(0)])
    min2=np.degrees(cum[100:]-cum[:-100]).min(0).reshape(-1,n)
    turns=(cum[-1]/(2*np.pi)).reshape(-1,n)
    kept=live.cpu().numpy().reshape(-1,n)
    success=kept&(min2>=15)&(turns>=args.steps*.02/10)
    ranking=np.lexsort((np.median(turns,1),np.median(min2,1),kept.sum(1),success.sum(1)))[::-1]
    rows=[dict(params=params[i].tolist(),passed=int(success[i].sum()),live=int(kept[i].sum()),
               turns=turns[i].tolist(),min2=min2[i].tolist()) for i in ranking]
    (here/'run/rhythm_screen.json').write_text(json.dumps(rows))
    print(rows[:3],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--variants',type=int,default=72);p.add_argument('--n',type=int,default=4)
    p.add_argument('--seed',type=int,default=798324);p.add_argument('--steps',type=int,default=800)
    search(p.parse_args())
