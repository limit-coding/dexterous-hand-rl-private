"""First-episode scoring of a continuous pose stream with zero switch delay."""
from pathlib import Path
import json
import sys
from task import SymmetricCycle
import torch
import numpy as np
from omegaconf import OmegaConf
from deployment.rl_player import RlPlayer
from deployment.rl_player_utils import read_cfg_omegaconf
from isaacgymenvs.tasks.gmh15_cube_terms import geodesic_angle

config, model, output, seed, degrees = sys.argv[1:]
seed = int(seed)
n = 100
cfg = read_cfg_omegaconf(config, 'cuda:0')
OmegaConf.set_struct(cfg, False)
cfg.task.env.update(dict(numEnvs=n,episodeLength=3001,targetDegrees=float(degrees),goalRequireStill=False,
                         goalSwitch='immediate',holdSteps=3,initialToleranceDegrees=10,
                         targetToleranceDegrees=10,evalToleranceDegrees=10,sequenceSeed=seed))
torch.manual_seed(seed)
np.random.seed(seed)
env = SymmetricCycle(OmegaConf.to_container(cfg.task,resolve=True),'cuda:0','cuda:0',-1,True)
player = RlPlayer(env.num_obs,env.num_acts,config,model,'cuda:0',num_envs=n)
obs = env.reset()
device=env.device
active=torch.ones(n,device=device,dtype=torch.bool)
dropped=torch.zeros_like(active)
invalid=torch.zeros_like(active)
consecutive=torch.zeros(n,device=device,dtype=torch.long)
condition=torch.full((n,1),50.,device=device)
from isaacgymenvs.tasks.gmh15_cube_terms import signed_rotation_about
import hashlib
initial=env.root_states[:,1,:7].cpu().numpy().copy()
initial_hash=hashlib.sha256(initial.tobytes()).hexdigest()
axis=torch.zeros((n,3),device=device);axis[:,0]=1
history=torch.empty((3000,n,4),device=device)
poses=[]
with torch.inference_mode():
    for t in range(3000):
        goal=env.goal_quat.clone()
        before=env.prev_cube_quat.clone()
        action=player.player.get_action(torch.cat((obs['obs'],condition),-1),is_deterministic=True).reshape(n,7)
        obs,_,done,info=env.step(action)
        err=torch.rad2deg(geodesic_angle(env.root_states[:,1,3:7],goal))
        invalid |= active & (~torch.isfinite(action).all(1) | info['invalid'].bool())
        dropped |= active & info['drop'].bool()
        valid=active & ~dropped & ~invalid
        consecutive=torch.where(valid & (err < 10),consecutive+1,0)
        hit=valid & info['reached'].bool()
        assert torch.equal(hit,valid & (consecutive>=3))
        consecutive=torch.where(hit,0,consecutive)
        dx=torch.rad2deg(signed_rotation_about(before,env.prev_cube_quat,axis))
        history[t]=torch.stack((err,hit,valid,dx),dim=1)
        if t % 2 == 0:
            cube=env.root_states[:,1]
            poses.append(torch.cat((env.dof_states[:,env.canonical_indices,0],cube[:,:3],cube[:,[6,3,4,5]]),dim=1).cpu().numpy().copy())
        active=valid if t==2999 else valid & ~done.bool()
        if (t+1)%500==0:print('sim_seconds',(t+1)/50,flush=True)

a=history.cpu().numpy()
live=active.cpu().numpy()
prefix=np.zeros(n,dtype=int)
laps=np.zeros(n,dtype=int)
late=np.zeros(n,dtype=bool)
for j in range(n):
    prev=0
    for step,t in enumerate(np.flatnonzero(a[:,j,1])):
        direction=(1.,-1.,-1.,1.)[step%4]
        if direction*a[prev:t+1,j,3].sum()<=0:break
        prefix[j]+=1
        if t>=2500:late[j]=True
        prev=t+1
    laps[j]=max(0,(prefix[j]-1)//4)
out=Path(output);out.parent.mkdir(exist_ok=True,parents=True)
result=dict(seed=seed,epoch=int(Path(model).parent.name),trials=n,reach=[int((prefix>=k).sum()) for k in range(1,10)],one_and_live=int(((laps>=1)&live).sum()),two_and_live=int(((laps>=2)&live).sum()),late_two_live=int(((laps>=2)&live&late).sum()),max_laps=int(laps.max()),drops=int(dropped.sum()),invalid=int(invalid.sum()))
np.savez_compressed(out.with_suffix('.npz'),trace=a,live=live,prefix=prefix,laps=laps,poses=np.array(poses),dt=.02)
temp=out.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2));temp.replace(out)
print(result,flush=True)
