"""Fit a differentiable short-horizon model, then optimize a constant grasp command by BPTT."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

p=argparse.ArgumentParser()
p.add_argument('data',type=Path)
p.add_argument('common',type=Path,help='Dex-SuperMimic rl/dex_supermimic/common.py')
p.add_argument('output',type=Path)
args=p.parse_args()
spec=importlib.util.spec_from_file_location('dex_common',args.common)
common=importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)
torch.manual_seed(81029)
device='cuda:0' if torch.cuda.is_available() else 'cpu'
data=np.load(args.data)
states=torch.as_tensor(data['states'],device=device)
commands=torch.as_tensor(data['target'],device=device)
valid=torch.as_tensor(data['valid'],device=device)
base=torch.as_tensor(data['initial'],device=device)
partition=torch.randperm(commands.shape[0],device=device)
train,validation=partition[128:],partition[:128]
s=states[:,train][valid[:,train]]
mean=s.mean(0)
scale=s.std(0).clamp_min(.055)
normalized=(states-mean)/scale
model=common.mlp(states.shape[-1]+7,[192,192],states.shape[-1],act=nn.SiLU,layer_norm=True).to(device)
optimizer=torch.optim.AdamW(model.parameters(),lr=.001)

def rollout(state, command):
    return state+model(torch.cat([state,(command-base)/.2],dim=-1))

def sample(dataset,horizon):
    t,j=torch.where(valid[horizon:,dataset])
    return t,dataset[j]

horizon=4
times,lanes=sample(train,horizon)
for i in range(1200):
    ix=torch.randint(len(times),(256,),device=device)
    t,j=times[ix],lanes[ix]
    x=normalized[t,j]
    loss=0.
    for h in range(1,horizon+1):
        x=rollout(x,commands[j])
        loss=loss+nn.functional.smooth_l1_loss(x,normalized[t+h,j])
    optimizer.zero_grad(); loss.backward(); optimizer.step()
model.requires_grad_(False)
with torch.no_grad():
    t,j=sample(validation,horizon)
    x=normalized[t,j]
    for h in range(horizon):
        x=rollout(x,commands[j])
    predicted=x*scale+mean
    truth=states[t+horizon,j]
    err=(predicted[:,:3]-truth[:,:3]).norm(dim=1)*10
    print('holdout_0.4s_position_error_mm',float(err.median()),flush=True)
    first=t==0
    print('holdout_start_0.4s_position_error_mm',float(err[first].median()),flush=True)
torch.save(dict(model=model.state_dict(),mean=mean,scale=scale,base=base),'dynamics.pt')
# The policy here is restricted to the requested fixed seven-motor grasp. Backpropagate
# through four 100 ms transitions to retain the original spin policy's starting pose.
params=nn.Parameter(torch.zeros(7,device=device))
optimizer=torch.optim.Adam([params],lr=.025)
x0=normalized[0,train[:96]]
target=states[0,train[:96]]
for i in range(120):
    cmd=base+.12*params.tanh()
    x=x0
    loss=0.
    for h in range(horizon):
        x=rollout(x,cmd.expand(len(x),-1))
        phys=x*scale+mean
        loss=loss+(phys[:,:3]-target[:,:3]).square().mean()+4*(phys[:,3:7]-target[:,3:7]).square().mean()
    loss+=.1*params.tanh().square().mean()
    optimizer.zero_grad();loss.backward();optimizer.step()
learned=(base+.12*params.tanh()).detach().clamp(0,1)
args.output.write_text(json.dumps([dict(name='original',closure=base.tolist()),
                                   dict(name='model_optimized',closure=learned.tolist())],indent=2))
print('optimized',learned.tolist(),flush=True)
