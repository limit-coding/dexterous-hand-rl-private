from common import *
import argparse
import json

def fit(models,opts,x,y,steps):
    losses=[]
    for _ in range(steps):
        i=torch.randint(len(x),(512,),device=x.device)
        for model,opt in zip(models,opts):
            a=model(x[i])
            loss=(a-y[i]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        losses.append(loss.detach())
    return float(torch.stack(losses).mean())

def run():
    torch.manual_seed(790441)
    path=here/'run'
    x,y=(b.cuda().float() for b in torch.load(path/'demo.pt'))
    models=[SpinHand(t).cuda() for t in (False,True)]
    opts=[torch.optim.AdamW(m.parameters(),lr=.0005) for m in models]
    paths=['enc','touch']
    print('initial imitation',fit(models,opts,x,y,2400),flush=True)
    def save(k):
        for name,m in zip(paths,models):
            torch.save(m.state_dict(),path/(name+str(k)+'.pt'))
    save(0)
    n=144
    sim,player=make(n,98477,810)
    for epoch in range(1,5):
        sim.reset_idx(torch.arange(n,device='cuda:0'))
        sim.compute_observations()
        player.init_rnn()
        hand=Hand(sim)
        extra=[];labels=[]
        with torch.no_grad():
            active=torch.ones(n,dtype=torch.bool,device='cuda:0')
            for t in range(800):
                h=hand.read()
                label=actor(player,sim.obs_buf)
                a=torch.cat((models[0](h[:n//2]),models[1](h[n//2:])))
                if t%36==0:
                    use_teacher=torch.rand(n,device=a.device)<(.45/epoch)
                a=torch.where(use_teacher[:,None],label,a)
                if t%2==0:
                    extra.append(h[active].clone())
                    labels.append(label[active].clone())
                _,_,done,info=sim.step(a)
                active &= ~(done.bool()|info['invalid'].bool())
        add_x,add_y=torch.cat(extra),torch.cat(labels)
        take=torch.randperm(len(add_x),device=x.device)[:32000]
        x=torch.cat((x,add_x[take]));y=torch.cat((y,add_y[take]))
        for opt in opts: opt.param_groups[0]['lr']=.00028
        print('aggregation',epoch,len(x),fit(models,opts,x,y,1400),flush=True)
        save(epoch)
if __name__=='__main__':run()
