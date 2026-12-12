from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root/'supermimic_spin'))
sys.path.insert(0,str(here.parent))
from physics import RotEnv,EnvCfg
from deployment.rl_player import RlPlayer
from isaacgymenvs.tasks.gmh15_cube_terms import axis_angle_quat,quat_multiply,geodesic_angle
from isaacgymenvs.utils.torch_jit_utils import quat_apply

def make(n,seed,episode):
    torch.manual_seed(seed)
    env=RotEnv(EnvCfg(n,'cuda:0',episode_steps=episode))
    sim=env.sim
    base=root/'stable60_v2'
    ck=base/'checks/28600/model.pth'
    config=base/'run/runs/00_GMH15CubeV2_measured7_s0/config.yaml'
    player=RlPlayer(sim.num_obs,sim.num_acts,str(config),str(ck),'cuda:0',num_envs=n).player
    return sim,player

def actor(player,obs):
    cond=torch.full_like(obs[:,:1],50.)
    return player.get_action(torch.cat((obs.clamp(-10,10),cond),-1),is_deterministic=True).reshape(-1,7)

def keys(sim,q,p):
    n=len(q)
    axes=sim.keypoint_offsets.expand(n,8,3).reshape(-1,3)
    return quat_apply(q[:,None,:].expand(n,8,4).reshape(-1,4),axes).reshape(n,8,3)+p[:,None,:]

def quat_exp(v):
    a=v.norm(dim=-1,keepdim=True)
    return torch.cat((.5*torch.sinc(a/(2*np.pi))*v,torch.cos(.5*a)),-1)

def logdelta(q1,q0):
    rel=quat_multiply(q1,torch.cat((-q0[:,:3],q0[:,3:]),-1))
    rel=rel*torch.where(rel[:,3:]<0,-1.,1.)
    v=rel[:,:3]
    a=v.norm(dim=-1,keepdim=True)
    return v*(2*torch.atan2(a,rel[:,3:])/a.clamp_min(1e-7))

class Observer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(45*2+3+6,256),nn.LayerNorm(256),nn.SiLU(),
                               nn.Linear(256,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,6))
        self.register_buffer('basis',torch.eye(3)[:2])
        self.register_buffer('origin',torch.tensor([0.,.08,.28]))

    def forward(self,last_hand,hand,pose):
        n=len(pose)
        axes=quat_apply(pose[:,None,3:].expand(n,2,4).reshape(-1,4),self.basis.expand(n,2,3).reshape(-1,3)).reshape(n,6)
        f=torch.cat((hand,(hand-last_hand).clamp(-1,1)*3,(pose[:,:3]-self.origin)*40,axes),-1)
        d=self.net(f)
        return torch.cat((pose[:,:3]+.002*d[:,:3],quat_multiply(quat_exp(.05*d[:,3:]),pose[:,3:])),dim=1)

def visual_obs(sim,hand_obs,pose,goal):
    actual=keys(sim,pose[:,3:],pose[:,:3])
    desired=keys(sim,goal,sim.cube_position.expand(len(pose),3))
    return torch.cat([hand_obs[:,:45],pose[:,3:],hand_obs[:,49:64],(actual-sim.palm_position).flatten(1),
                      (actual-desired).flatten(1),hand_obs[:,-3:]],dim=1)

def update_goal(pose,goal,init):
    q=pose[:,3:]
    axis=torch.zeros_like(q[:,:3])
    axis[:,0]=1.
    advance=init | (geodesic_angle(q,goal)<np.deg2rad(5))
    return torch.where(advance[:,None],quat_multiply(axis_angle_quat(axis,np.pi/12),q),goal)
