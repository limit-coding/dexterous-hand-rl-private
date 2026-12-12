from isaacgym import gymapi
from shared import *
import time,json
torch.set_num_threads(2)
n=192
sim,player=make(n,84127,430)
start=time.monotonic()
h=[];poses=[];valid=[]
with torch.no_grad():
    for t in range(650):
        o=sim.obs_buf.clone()
        h.append(o[:,:45].clone())
        poses.append(sim.root_states[:,1,:7].clone())
        a=actor(player,o)
        a[n//2:]=(a[n//2:]+.23*torch.randn_like(a[n//2:])).clamp(-1,1)
        _,_,done,info=sim.step(a)
        valid.append(~(done.bool() | info['invalid'].bool()).clone())
        if t%100==0: print('collect',t,flush=True)
H=torch.stack(h);P=torch.stack(poses);V=torch.stack(valid)
model=Observer().cuda()
optimizer=torch.optim.AdamW(model.parameters(),lr=.00055)
def batch(lo,hi,length,B):
    t=torch.randint(len(H)-length,(B,),device='cuda')
    e=torch.randint(lo,hi,(B,),device='cuda')
    good=V[t[:,None]+torch.arange(length+1,device='cuda'),e[:,None]].all(1)
    return t[good],e[good]
def loss(t,e,L,noise):
    truth=P[t,e]
    pose=torch.cat((truth[:,:3]+torch.randn_like(truth[:,:3])*.002*noise,
                    quat_multiply(quat_exp(torch.randn_like(truth[:,:3])*.075*noise),truth[:,3:])),1)
    total=0
    for j in range(L):
        pose=model(H[t+j,e],H[t+j+1,e],pose)
        target=P[t+j+1,e]
        pos=(pose[:,:3]-target[:,:3])/.004
        ang=logdelta(target[:,3:],pose[:,3:])/.08
        total+=torch.nn.functional.smooth_l1_loss(torch.cat((pos,ang),1),torch.zeros_like(torch.cat((pos,ang),1)))
    return total/L
for i in range(1400):
    L=3 if i<500 else 7
    t,e=batch(0,168,L,384)
    value=loss(t,e,L,.6)
    optimizer.zero_grad();value.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
    optimizer.step()
    if (i+1)%200==0:
        with torch.no_grad():
            t,e=batch(168,192,8,512)
            print('update',i+1,'valid_loss',float(loss(t,e,8,0)),flush=True)
torch.save(model.state_dict(),here/'observer.pt')
(here/'observer_run.json').write_text(json.dumps(dict(steps=n*650,updates=1400,seed=84127,elapsed_s=time.monotonic()-start)))
