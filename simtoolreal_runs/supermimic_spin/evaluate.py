from isaacgym import gymapi
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from physics import RotEnv,EnvCfg
from nets import Actor
from rot import so3_log

p=argparse.ArgumentParser()
p.add_argument('checkpoint',type=Path)
p.add_argument('output',type=Path)
p.add_argument('seed',type=int)
args=p.parse_args()
torch.manual_seed(args.seed)
env=RotEnv(EnvCfg(100,'cuda:0',episode_steps=3000))
ck=torch.load(args.checkpoint,map_location='cuda:0')
actor=Actor(env.obs_dim,7,hidden=ck['hidden']).to(env.dev)
actor.load_state_dict(ck['actor'])
actor.eval()
active=torch.ones(100,dtype=torch.bool,device=env.dev)
drops=torch.zeros_like(active)
invalid=torch.zeros_like(active)
history=[]
check=[]
with torch.no_grad():
    for t in range(3000):
        action=actor(env.obs())
        row=env.step(action)
        bad= row['bad'] | ~torch.isfinite(action).all(-1)
        rot=row['rotation']
        matrix_delta=so3_log(row['x1'][:,33:42].reshape(-1,3,3) @ row['x0'][:,33:42].reshape(-1,3,3).transpose(-1,-2))[:,0]
        history.append(torch.where(active,rot.nan_to_num(),0.))
        check.append(torch.where(active & ~bad,(rot-matrix_delta).abs(),0.))
        drops|=active & row['drop']
        invalid|=active & bad
        if t<2999:
            active &= ~row['done']
        if (t+1)%500==0:
            print('evaluated_sim_seconds',(t+1)/50,flush=True)
summed=torch.cat([torch.zeros(1,100,device=env.dev),torch.stack(history)]).cumsum(0)
turns=summed[-1]/(2*np.pi)
tail=(summed[-1]-summed[-501])/(2*np.pi)
minimum=torch.rad2deg((summed[100:]-summed[:-100]).min(0).values)
passed=active & ~drops & ~invalid & (turns>=6) & (tail>=1) & (minimum>=15)
gap=float(torch.stack(check).max())
if not np.isfinite(gap) or gap>.001:
    raise RuntimeError('Mismatch between quaternion and rotation-matrix check: '+str(gap))
out=dict(iteration=ck['iteration'],seed=args.seed,trials=100,passed=int(passed.sum()),drops=int(drops.sum()),
         invalid=int(invalid.sum()),six_turns=int((turns>=6).sum()),tail_ok=int((tail>=1).sum()),
         window_ok=int((minimum>=15).sum()),median_turns=float(np.median(turns.cpu().numpy())),
         median_last10=float(np.median(tail.cpu().numpy())),max_step_angle_error_rad=gap)
tmp=args.output.with_suffix('.tmp')
tmp.write_text(json.dumps(out,indent=2))
tmp.replace(args.output)
print(out,flush=True)
