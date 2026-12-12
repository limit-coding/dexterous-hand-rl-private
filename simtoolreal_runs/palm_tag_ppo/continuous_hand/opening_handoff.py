"""Screen transient entry timing while returning to the frozen encoder/tactile gait by 4 s."""
from argparse import ArgumentParser
from itertools import product
import json
from common import Hand, here, np, spin_sim, torch
from isaacgym import gymtorch
from tactile_handoff import TactileHandoff

class OpeningHandoff(TactileHandoff):
    def __init__(self, params, device, shift_s, shift_cycles):
        super().__init__(params, device, .25, 1.5)
        self.shifted_start = self.p[:,7] + shift_s
        self.entry_phase = shift_cycles
        self.nominal_start = self.p[:,7].clone()
        self.nominal_first = torch.ceil(self.nominal_start/.02)
        self.shifted_first = torch.ceil(self.shifted_start/.02)

    def reference(self,h):
        if self.t>=200:
            return super().reference(h)
        t=self.t
        nominal_phase=self.phase
        advance=self.p[:,0]*.02
        nominal_ticks=(t-self.nominal_first).clamp_min(0)
        shifted_ticks=(t-self.shifted_first).clamp_min(0)
        weight=1. if t<=100 else .5*(1+np.cos(np.pi*(t-100)/100))
        self.phase=nominal_phase + weight*(self.entry_phase+(shifted_ticks-nominal_ticks)*advance)
        self.p[:,7]=self.shifted_start
        desired=super().reference(h)
        self.p[:,7]=self.nominal_start
        self.phase=nominal_phase + (t*.02>=self.nominal_start)*.02*self.p[:,0]
        return desired

@torch.no_grad()
def run(args):
    torch.manual_seed(args.seed)
    if args.finalists:
        pool=json.loads((here/'run'/args.finalists).read_text())['shortlist']
    else:
        pool=list(product([-.24,-.12,0.,.12,.24],[-.18,-.09,0.,.09,.18]))
    pool=[[0.,0.]]+[list(c) for c in pool if tuple(c)!=(0.,0.)]
    n=args.n
    params=json.loads((here/'run/rhythm_a7.json').read_text())[0]['params']
    total=len(pool)*n
    sim=spin_sim(total,args.steps+10)
    device=sim.root_states.device
    ids=torch.arange(total,device=device)
    jitter=np.random.default_rng(args.seed).uniform(-.0005,.0005,(n,3))
    sim.reset_idx(ids)
    sim.root_states[:,1,:3]=sim.cube_position+torch.as_tensor(np.tile(jitter,(len(pool),1)),device=device)
    cube=(ids*2+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(cube),len(ids))
    sim.compute_observations()
    start,phase=torch.as_tensor(np.repeat(pool,n,axis=0),dtype=torch.float32,device=device).T
    ctrl=OpeningHandoff(np.tile(params,(total,1)),device,start,phase)
    hand=Hand(sim)
    live=torch.ones_like(ids,dtype=torch.bool)
    drop=torch.zeros_like(live)
    progress=[]
    for t in range(args.steps):
        _,_,done,info=sim.step(ctrl(hand.read()))
        progress.append(torch.where(live,info['rotation_toward_goal'],0.).cpu().numpy().copy())
        drop|=live & info['drop'].bool()
        live &= ~(done.bool()|info['invalid'].bool())
        if (t+1)%500==0:print('steps',t+1,flush=True)
    cumulative=np.vstack((np.zeros(total),np.cumsum(progress,axis=0,dtype=float)))
    min_window=np.rad2deg(cumulative[100:]-cumulative[:-100]).min(0)
    turns=cumulative[-1]/(2*np.pi)
    passed=live.cpu().numpy() & (min_window>=15) & (turns>=args.steps*.002)
    if args.steps>=500:
        passed &= (cumulative[-1]-cumulative[-501])/(2*np.pi)>=1
    rows=[]
    for i,c in enumerate(pool):
        sl=slice(i*n,(i+1)*n)
        rows.append(dict(entry=c,passed=passed[sl].tolist(),drops=drop[sl].cpu().tolist(),
                         min2=min_window[sl].tolist(),turns=turns[sl].tolist()))
    ranking=sorted(rows[1:],key=lambda r:(sum(r['passed']),-sum(r['drops']),np.quantile(r['min2'],.2)),reverse=True)
    report=dict(seed=args.seed,seconds=args.steps*.02,n=n,shortlist=[r['entry'] for r in ranking[:5]],rows=rows)
    (here/'run'/(args.out+'.json')).write_text(json.dumps(report))
    print('control',sum(rows[0]['passed']),'top',[(r['entry'],sum(r['passed'])) for r in ranking[:5]],flush=True)

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--seed',type=int,required=True);p.add_argument('--out',required=True)
    p.add_argument('--n',type=int,required=True);p.add_argument('--steps',type=int,required=True)
    p.add_argument('--finalists')
    run(p.parse_args())
