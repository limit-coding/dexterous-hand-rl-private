from common import *
import json

@torch.no_grad()
def collect():
    n=112
    sim,player=make(n,718263,3010)
    torch.manual_seed(718264)
    sim.reset_idx(torch.arange(n,device='cuda:0'))
    sim.compute_observations()
    hand=Hand(sim)
    live=torch.ones(n,dtype=torch.bool,device='cuda:0')
    drops=torch.zeros_like(live)
    invalid=torch.zeros_like(live)
    histories=[];labels=[];deltas=[]
    for t in range(3000):
        h=hand.read()
        a=actor(player,sim.obs_buf)
        if t<125 or t%4==0:
            histories.append(h[live].half().cpu())
            labels.append(a[live].half().cpu())
        _,_,done,info=sim.step(a)
        deltas.append(torch.where(live,info['rotation_toward_goal'],0.).cpu().numpy().copy())
        drops|=live&info['drop'].bool()
        invalid|=live&info['invalid'].bool()
        live &= ~(done.bool()|info['invalid'].bool())
        if t==399:
            torch.save((torch.cat(histories),torch.cat(labels)),here/'run/demo_early.pt')
        if (t+1)%500==0:print('teacher seconds',(t+1)/50,flush=True)
    s=score(np.array(deltas),drops.cpu().numpy(),invalid.cpu().numpy(),live.cpu().numpy())
    (here/'run/teacher.json').write_text(json.dumps(s))
    torch.save((torch.cat(histories),torch.cat(labels)),here/'run/demo.pt')
    print('teacher passed',sum(s['passed']), 'of',n,flush=True)
collect()
