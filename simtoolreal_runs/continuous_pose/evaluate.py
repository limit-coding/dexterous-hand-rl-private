"""First-episode scoring of a continuous pose stream with zero switch delay."""
from pathlib import Path
import json
import sys
from task import ContinuousPose
import torch
import numpy as np
from omegaconf import OmegaConf
from deployment.rl_player import RlPlayer
from deployment.rl_player_utils import read_cfg_omegaconf
from isaacgymenvs.tasks.gmh15_cube_terms import geodesic_angle

config, model, output, seed = sys.argv[1:]
seed = int(seed)
n = 300
cfg = read_cfg_omegaconf(config, 'cuda:0')
OmegaConf.set_struct(cfg, False)
cfg.task.env.update(dict(numEnvs=n,episodeLength=3001,targetDegrees=90,goalRequireStill=False,
                         goalSwitch='immediate',holdSteps=3,initialToleranceDegrees=10,
                         targetToleranceDegrees=10,evalToleranceDegrees=10,sequenceSeed=seed))
torch.manual_seed(seed)
np.random.seed(seed)
env = ContinuousPose(OmegaConf.to_container(cfg.task,resolve=True),'cuda:0','cuda:0',-1,True)
player = RlPlayer(env.num_obs,env.num_acts,config,model,'cuda:0',num_envs=n)
obs = env.reset()
device=env.device
active=torch.ones(n,device=device,dtype=torch.bool)
dropped=torch.zeros_like(active)
invalid=torch.zeros_like(active)
consecutive=torch.zeros(n,device=device,dtype=torch.long)
condition=torch.full((n,1),50.,device=device)
events=[]
with torch.inference_mode():
    for t in range(3000):
        goal=env.goal_quat.clone()
        action=player.player.get_action(torch.cat((obs['obs'],condition),-1),is_deterministic=True).reshape(n,7)
        obs,_,done,info=env.step(action)
        err=torch.rad2deg(geodesic_angle(env.root_states[:,1,3:7],goal))
        invalid |= active & (~torch.isfinite(action).all(1) | info['invalid'].bool())
        dropped |= active & info['drop'].bool()
        valid=active & ~dropped & ~invalid
        consecutive=torch.where(valid & (err < 10),consecutive+1,0)
        reached=valid & info['reached'].bool()
        assert torch.equal(reached,valid & (consecutive>=3))
        consecutive=torch.where(reached,0,consecutive)
        switched=(env.goal_quat-goal).abs().amax(dim=1)>1e-5
        assert torch.equal(switched[valid], reached[valid])
        events.append(torch.stack((err,reached,valid,torch.rad2deg(env.angle_error)),dim=1).cpu().numpy())
        active=valid if t==2999 else valid & ~done.bool()
        if (t+1)%500==0:print('sim_seconds',(t+1)/50,flush=True)

trace=np.asarray(events)
survived=active.cpu().numpy()
groups=[]
for group,label in enumerate(['forward90','reversals90','spatial']):
    ids=np.arange(group,n,3)
    hits=trace[:,ids,1].sum(axis=0)
    latency=[]; censored=0
    for lane in ids:
        reached=np.flatnonzero(trace[:,lane,1])
        for k,t in enumerate(reached):
            stop=int(reached[k+1]+1) if k+1<len(reached) else 3000
            part=trace[t+1:stop,lane]
            progress=np.flatnonzero((part[:,2]>0)&(part[:,0]<=trace[t,lane,3]-5))
            if len(progress):latency.append(float(progress[0]+1)*env.control_dt)
            else:censored+=1
    group_errors=trace[:,ids,0][trace[:,ids,1].astype(bool)]
    groups.append(dict(task=label,trials=len(ids),three_and_survive=int((survived[ids]&(hits>=3)).sum()),
                       mean_goals=float(hits.mean()),median_goals=float(np.median(hits)),
                       at_least_one=int((hits>=1).sum()),survived=int(survived[ids].sum()),
                       drops=int(dropped.cpu().numpy()[ids].sum()),invalid=int(invalid.cpu().numpy()[ids].sum()),
                       median_hit_error_deg=float(np.median(group_errors)) if len(group_errors) else None,
                       median_switch_progress_s=float(np.median(latency)) if latency else None,
                       switch_with_progress=len(latency),switch_censored=censored))
output=Path(output)
np.savez_compressed(output.with_suffix('.npz'),trace=trace,survived=survived)
tmp=output.with_suffix('.tmp')
tmp.write_text(json.dumps(dict(seed=seed,model=model,groups=groups),indent=2))
tmp.replace(output)
print(groups,flush=True)
