"""Fit phase-aligned hand feedback. Future teacher motor TARGETS define the next stroke."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.signal import find_peaks

class StrokeFeedback(nn.Module):
    def __init__(self,touch=True):
        super().__init__()
        self.touch=touch
        size=(26 if touch else 21)*4+3
        self.net=nn.Sequential(nn.Linear(size,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,8))
    def forward(self,h,phase,age):
        if not self.touch:h=h[:,:,:21]
        inputs=torch.cat((h.flatten(1),torch.cos(phase*6.2831853)[:,None],torch.sin(phase*6.2831853)[:,None],age.clamp(0,8)[:,None]/4-1),dim=1)
        return self.net(inputs)

def fit(data,scores,dest,touch):
    x,_=torch.load(data,map_location='cpu',weights_only=True)
    passed=np.asarray(json.loads(Path(scores).read_text())['passed'])
    tr=x.reshape(-1,len(passed),4,26).float()
    targets=(tr[:,:,-1,7:14].numpy()+1)/2
    times=np.r_[np.arange(125),np.arange(128,3000,4)]*.02
    assert len(times)==len(tr)
    rows=[];conditions=[];ys=[]
    for j in np.flatnonzero(passed):
        # Only align well-formed full teacher strokes, after 50 Hz startup segment.
        peaks=find_peaks(targets[125:,j,2],distance=5,prominence=.12)[0]+125
        for a,b in zip(peaks[:-1],peaks[1:]):
            if not 6<=b-a<=12 or b+1>=len(tr):continue
            i=np.arange(a,b)
            rows.append(np.c_[i,np.full(len(i),j)])
            conditions.append(np.c_[(i-a)/(b-a),times[i]])
            ys.append(np.c_[targets[i+1,j],np.full(len(i),1/(times[b]-times[a]))])
    t,j=np.concatenate(rows).T
    h=tr[t,j]
    cond=torch.tensor(np.concatenate(conditions),dtype=torch.float32)
    y=torch.tensor(np.concatenate(ys),dtype=torch.float32)
    dev='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    torch.manual_seed(54381)
    h,cond,y=(v.to(dev) for v in (h,cond,y))
    model=StrokeFeedback(touch).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=.0006)
    target_scale=torch.tensor([1,2,3,3,1,3,1,.35],device=dev)
    for step in range(2700):
        idx=torch.randint(len(y),(384,),device=dev)
        xcond=cond[idx]
        # Phase jitter lets the controller accommodate phase drift relative to contact.
        z=model(h[idx],xcond[:,0]+torch.randn(len(idx),device=dev)*.035,xcond[:,1])
        loss=((z-y[idx])*target_scale).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    torch.save(model.cpu().state_dict(),dest)
    print('examples',len(y),'targets loss',float(loss))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['data','scores','dest']:p.add_argument(k)
    p.add_argument('--no-touch',action='store_true')
    args=p.parse_args();fit(args.data,args.scores,args.dest,not args.no_touch)
