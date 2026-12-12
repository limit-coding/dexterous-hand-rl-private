"""Closed-loop retrieval of short teacher motor segments using hand feedback alone."""
from common import *
from argparse import ArgumentParser
import json

def build(data,stats,out):
    x,_=torch.load(data,map_location='cpu')
    n=len(stats['passed'])
    paths=x.reshape(-1,n,4,26).float()
    # All rows become equally spaced by four 20 ms updates.
    ix=list(range(0,125,4))+list(range(125,len(paths)))
    paths=paths[ix][:,np.asarray(stats['passed'])]
    # Store each contiguous exemplar path. Next indices cannot wrap into another lane.
    bank=paths.transpose(0,1).contiguous()
    torch.save(bank.half(),out)

def features(h):
    current=h[:,-1]
    enc=current[:,:7]
    target=current[:,7:14]
    # Relative load and motion resolve states at similar motor setpoints.
    return torch.cat((target,enc-target,current[:,21:],
                      current[:,:7]-h[:,0,:7],target-h[:,0,7:14],
                      current[:,14:21]),1)

class Library:
    def __init__(self,params,device):
        self.p=torch.tensor(params,device=device,dtype=torch.float32)
        memory=torch.load(here/'run/strokes.pt',map_location='cpu').to(device).float()
        self.L=memory.shape[1]
        self.dim=memory.shape[0]*self.L
        self.pos=memory[:,:,-1,7:14].reshape(-1,7)*.5+.5
        fx=features(memory.reshape(-1,4,26))
        self.mean=fx.mean(0)
        self.sd=fx.std(0).clamp_min(.065)
        fx=(fx-self.mean)/self.sd
        self.groups=[]
        for sl in (slice(0,7),slice(7,14),slice(14,19),slice(19,33),slice(33,40)):
            x=fx[:,sl].contiguous()
            self.groups.append((x.T.contiguous(),x.square().sum(1)))
        self.clock=torch.arange(self.dim,device=device)%self.L
        self.k=0
        self.prev=None

    def __call__(self,h):
        if self.k%4==0:
            fx=(features(h)-self.mean)/self.sd
            target=(h[:,-1,7:14]+1)/2
            p=self.p
            ds=0
            for i,(beg,end) in enumerate(((0,7),(7,14),(14,19),(19,33),(33,40))):
                x=fx[:,beg:end]
                trans,norm=self.groups[i]
                w=p[:,i:i+1]
                ds=ds+w*(x.square().sum(1,keepdim=True)+norm-2*x@trans)/(end-beg)
            # During acquisition match hand postures from the beginning of a demonstration.
            age=self.k//4
            if age<32:
                ds+=.032*(self.clock-age).clamp(-28,28).square()
            else:
                ds[:,self.clock<18]=float('inf')
            ds[:,self.clock>=self.L-2]=float('inf')
            dist,j=ds.min(1)
            if self.prev is not None:
                nxt=self.prev+1
                continuation=ds.gather(1,nxt[:,None]).flatten()
                j=torch.where(continuation<=dist*p[:,5]+p[:,6],nxt,j)
            self.prev=j
            self.start=target
            # Match the relative target trajectory and gradually pull toward its absolute envelope.
            self.goal=target+(self.pos[j+1]-self.pos[j])*p[:,7:8]+p[:,8:9]*(self.pos[j]-target)
        motor=(h[:,-1,7:14]+1)/2
        phase=(self.k%4+1)/4
        desired=torch.lerp(self.start,self.goal,phase)
        self.k+=1
        return ((desired.clamp(0,1)-motor)/.025).clamp(-1,1)

if __name__=='__main__':
    path=here/'run'
    build(path/'demo.pt',json.loads((path/'teacher.json').read_text()),path/'strokes.pt')
