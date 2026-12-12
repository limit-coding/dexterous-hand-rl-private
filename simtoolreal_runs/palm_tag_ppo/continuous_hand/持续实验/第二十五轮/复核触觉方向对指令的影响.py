"""Hold encoder, commands and tactile magnitudes fixed and intervene only on signed components."""
from pathlib import Path
import json
import sys
import time
import hashlib
import numpy as np
import torch
from torch import nn

folder=Path(__file__).resolve().parent
records=folder.parent/'第二十三轮'
sys.path.insert(0,str(records/'手部转角估计'))
from vector_estimate import read_vectors
from estimate import write
torch.set_num_threads(1)

def load_actor(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    layers=nn.Sequential(nn.Linear(52,96),nn.Tanh(),nn.Linear(96,64),nn.Tanh(),nn.Linear(64,3))
    layers.load_state_dict({k.removeprefix('actor.'):v for k,v in ck['model'].items() if k.startswith('actor.')})
    return layers.eval()

def inputs():
    rows=[]
    for label in 'AB':
        d=read_vectors(records/f'fusion_observer23_{label}_past2.npz')
        assert int(d['seed'])=={'A':467392,'B':751863}[label]
        # Validity is evaluated at the current decision. Use a fixed one-second stride.
        slots=np.flatnonzero(d['ticks'][d['take']]%50==0)
        for i,name in enumerate(d['names']):
            sl=slice(i*int(d['n']),(i+1)*int(d['n']))
            mask=d['valid'][slots,sl]
            x=d['x'][d['take'][slots],sl][mask]
            v=d['vector'][d['take'][slots],sl][mask]
            np.testing.assert_allclose(np.linalg.norm(v,axis=2),x[:,14:19],atol=2.e-5)
            rows.append((int(d['seed']),str(name),torch.from_numpy(x),torch.from_numpy(v.reshape(-1,15))))
    return rows

@torch.no_grad()
def check(paths,rows):
    models=[load_actor(path) for path in paths]
    summaries=[]
    for seed,name,x,v in rows:
        zero=torch.cat([x,torch.zeros_like(v)],dim=1)
        aligned=torch.cat([x,v],dim=1)
        reversed_axes=torch.cat([x,-v],dim=1)
        # Masking is an offline sensitivity diagnostic; the physical trial uses the full controller.
        scalar=models[0](aligned).tanh()
        torch.testing.assert_close(scalar,models[0](zero).tanh(),atol=1.e-7,rtol=0)
        full=models[1](aligned).tanh()
        residual=.05*(full-models[1](zero).tanh()).abs()
        reversal=.05*(full-models[1](reversed_axes).tanh()).abs()
        assert residual.max().item()>1.e-7
        summaries.append(dict(seed=seed,material=name,decisions=len(x),
                              mean_masked_delta_by_motor=residual.mean(0).tolist(),
                              mean_axis_reversal_delta_by_motor=reversal.mean(0).tolist(),
                              p95_largest_motor_delta=float(torch.quantile(residual.amax(1),.95))))
    return dict(weights=[dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],rows=summaries)

if __name__=='__main__':
    data=inputs()
    for stage in ['smoke',1,4]:
        prefix='fusion_vectorppo25_smoke' if stage=='smoke' else 'fusion_vectorppo25'
        it=1 if stage=='smoke' else stage
        weights=[folder/f'{prefix}_{b}_iter{it:02d}.pt' for b in ['magnitude','direction']]
        dest=folder/f'触觉方向指令复核_{stage}.json'
        while not dest.exists():
            if all(p.exists() for p in weights):
                write(dest,check(weights,data))
            else:
                time.sleep(35)
