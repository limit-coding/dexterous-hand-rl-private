from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from channels import contact_channels
here=Path(__file__).resolve().parent
p=here.parents[1]/'第二十九轮/fusion_sense29_fit_hand.npz'
with np.load(p) as z:
    assert int(z['seed'])==639281
    end=z['end'][384:]
    ticks=z['ticks']
    x=z['x'][:,384:][(ticks[:,None]<500)&((end<0)|(ticks[:,None]<end[None,:]))]
x=torch.as_tensor(x,dtype=torch.float64)
v=dict(seed=639281,windows=len(x),source=hashlib.sha256(p.read_bytes()).hexdigest(),branches={})
for b in ('plain','coupled'):
    extra=contact_channels(x,b=='coupled')
    v['branches'][b]={'mean':extra.mean(0).tolist(),'sd':extra.std(0,unbiased=False).clamp_min(.03).tolist()}
(here/'calibration.json').write_text(json.dumps(v,indent=2))
