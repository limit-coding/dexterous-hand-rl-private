"""Fixed-axis closed-loop trials. No physical state is rewritten during a scored trial."""
from isaacgym import gymapi
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from deployment.rl_player import RlPlayer
from deployment.rl_player_utils import read_cfg_omegaconf
from isaacgymenvs.tasks.gmh15_cube import GMH15Cube

p=argparse.ArgumentParser()
p.add_argument('config')
p.add_argument('model')
p.add_argument('designs',type=Path)
p.add_argument('output',type=Path)
p.add_argument('--trials',type=int,default=12)
p.add_argument('--seed',type=int,required=True)
p.add_argument('--trace',action='store_true')
args=p.parse_args()
designs=json.loads(args.designs.read_text())
n=args.trials*len(designs)
device='cuda:0'
torch.manual_seed(args.seed)
np.random.seed(args.seed)
cfg=read_cfg_omegaconf(args.config,device)
OmegaConf.set_struct(cfg,False)
cfg.task.env.update({'numEnvs':n,'episodeLength':3001,'goalAxis':[1,0,0],'evalToleranceDegrees':5.})
env=GMH15Cube(OmegaConf.to_container(cfg.task,resolve=True),device,device,-1,True)
player=RlPlayer(env.num_obs,env.num_acts,args.config,args.model,device,num_envs=n)
torch.manual_seed(args.seed+1)
obs=env.reset()
params=lambda key: torch.tensor([v[key] for v in designs],device=device,dtype=torch.float32).repeat((args.trials,1)).reshape(n,-1) if isinstance(designs[0][key],list) else torch.tensor([v[key] for v in designs],device=device,dtype=torch.float32).repeat(args.trials).reshape(n,1)
mode=params('id')
gain=params('gain')
anchor=params('anchor')
pull=params('pull')
low=params('low')
high=params('high')
unmodified=(gain==1) & (pull==0).all(-1,keepdim=True) & (low==0).all(-1,keepdim=True) & (high==1).all(-1,keepdim=True)
with_center = 'center_gain' in designs[0]
if with_center:
    center_gain=params('center_gain').reshape(n,3,7)
    support=torch.tensor([.0027,.0717,.2873],device=device)
with_cycle = 'frequency' in designs[0]
if with_cycle:
    frequency=params('frequency')
    coupling=params('coupling')
    amplitude=params('amplitude')
    phase_offset=params('phase_offset')
    phase=torch.zeros((n,1),device=device)
    start_after=round(1.5/env.control_dt)
assert np.isclose(env.control_dt,.02)
active=torch.ones(n,dtype=torch.bool,device=device)
drops=torch.zeros_like(active)
invalid=torch.zeros_like(active)
angle=torch.zeros(n,device=device)
history=torch.zeros((100,n),device=device)
min_window=torch.full_like(angle,float('inf'))
speed=torch.zeros_like(angle)
poses=[]
with torch.inference_mode():
    for step in range(3000):
        act=player.player.get_action(torch.cat([obs['obs'],mode],-1),is_deterministic=True).reshape(n,7)
        target=env.motor_targets
        step_limit=cfg.task.env.actionDelta
        # Blend the policy update with weak return toward the nominal, successful grasp envelope.
        reference=anchor
        if with_cycle and step>=start_after:
            # An autonomous ring/thumb cycle stays within the original servo slew limit.
            # Synchronise with the measured motor targets, allowing feedback to slow the gait.
            motor_phase=torch.atan2((target[:,5:6]-anchor[:,5:6])/.16,
                                    (target[:,2:3]-anchor[:,2:3])/.16)
            phase+=env.control_dt*(2*math.pi*frequency+coupling*torch.sin(motor_phase-phase))
            reference=anchor+amplitude*torch.cos(phase+phase_offset)
        if with_center and step>=75:
            offset=((env.root_states[:,1,:3]-support)/.010).clamp(-1.5,1.5)
            reference=reference+torch.bmm(offset.unsqueeze(1),center_gain).squeeze(1)
        desired=target+step_limit*(gain*act+pull*(reference-target))
        if with_cycle and step<start_after:
            desired=torch.where(frequency>0,target+step_limit*act,desired)
        desired=torch.minimum(torch.maximum(desired,low),high)
        adjusted=((desired-target)/step_limit).clamp(-1,1)
        adjusted=torch.where(unmodified,act,adjusted)
        obs,_,done,info=env.step(adjusted)
        failed=info['invalid'].bool()|~torch.isfinite(adjusted).all(-1)
        invalid|=active&failed
        drops|=active&info['drop'].bool()
        delta=torch.where(active,info['rotation_toward_goal'].nan_to_num(),0.)
        angle+=delta
        k=step%100
        if step>=99:
            min_window=torch.minimum(min_window,angle-history[k])
        history[k]=angle
        if step==2499: before_tail=angle.clone()
        if args.trace:
            cube=env.root_states[:,1]
            poses.append(torch.cat([env.dof_states[:,env.canonical_indices,0],cube[:,:3],cube[:,[6,3,4,5]]],-1).cpu().numpy().copy())
        if step<2999: active&=~done.bool()
        if (step+1)%500==0: print('sim_seconds',(step+1)/50,flush=True)
total=angle/(2*math.pi)
tail=(angle-before_tail)/(2*math.pi)
min_deg=torch.rad2deg(min_window)
met=active & ~invalid & ~drops & (min_deg>=15) & (total>=6) & (tail>=1)
def cpu(t):return t.cpu().numpy()
rows=[]
for i,design in enumerate(designs):
    idx=slice(i,None,len(designs))
    rows.append(dict(design=design,tested=args.trials,passed=int(met[idx].sum()),drops=int(drops[idx].sum()),invalid=int(invalid[idx].sum()),window_ok=int((min_deg[idx]>=15).sum()),six_turns=int((total[idx]>=6).sum()),tail_ok=int((tail[idx]>=1).sum()),median_total=float(np.median(cpu(total[idx]))),median_tail=float(np.median(cpu(tail[idx]))),median_min_2s_deg=float(np.median(cpu(min_deg[idx])))))
args.output.write_text(json.dumps(dict(seed=args.seed,checkpoint=args.model,rows=rows),indent=2))
if args.trace:np.savez_compressed(args.output.with_suffix('.npz'),qpos=poses,passed=cpu(met),total=cpu(total),tail=cpu(tail),dt=.02)
