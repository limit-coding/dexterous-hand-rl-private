"""World-frame state and seven-actuator interface to the fixed-axis PPO test scene."""
from isaacgym import gymapi
from dataclasses import dataclass
from pathlib import Path
import torch
from omegaconf import OmegaConf
from deployment.rl_player_utils import read_cfg_omegaconf
from isaacgymenvs.tasks.gmh15_cube import GMH15Cube
from rot import quat_to_mat, so3_log


@dataclass
class EnvCfg:
    num_envs: int
    device: str
    episode_steps: int = 500
    w_drop: float = 5.
    drop_dist: float = .11


class RotEnv:
    def __init__(self, cfg):
        self.cfg = cfg
        self.N = cfg.num_envs
        self.dev = torch.device(cfg.device)
        config = Path.home() / 'simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml'
        settings = read_cfg_omegaconf(str(config), cfg.device)
        OmegaConf.set_struct(settings, False)
        settings.task.env.update(dict(numEnvs=self.N, episodeLength=cfg.episode_steps+1, goalAxis=[1,0,0],evalToleranceDegrees=5.))
        self.sim = GMH15Cube(OmegaConf.to_container(settings.task,resolve=True),cfg.device,cfg.device,-1,True)
        self.sim.reset()
        assert self.sim.action_mode=='delta' and self.sim.control=='measured7'
        assert abs(self.sim.control_dt-.02)<1e-6 and settings.task.env.actionDelta==.025
        self.p0 = self.sim.cube_position
        self.lo, self.hi = torch.zeros(7,device=self.dev), torch.ones(7,device=self.dev)
        self.goal = torch.eye(3,device=self.dev).expand(self.N,3,3)
        self.obs_dim = self.obs().shape[-1]

    @property
    def target(self):
        return self.sim.motor_targets

    def state(self):
        cube = self.sim.root_states[:,1]
        rot = quat_to_mat(cube[:,[6,3,4,5]])
        joints = self.sim.dof_states
        return torch.cat((joints[:,:,0],joints[:,:,1],cube[:,:3],rot.flatten(1),cube[:,7:13]),1)

    @staticmethod
    def split(x):
        return x[...,:15],x[...,15:30],x[...,30:33],x[...,33:42].unflatten(-1,(3,3)),x[...,42:45],x[...,45:48]

    def obs_from(self,x,target,last_action,goal):
        q,dq,p,r,v,w = self.split(x)
        return torch.cat((q, .1*dq, target,last_action,(p-self.p0)*20,r.flatten(-2),v*5,w*.2),-1)

    def obs(self):
        return self.obs_from(self.state(),self.target,self.sim.actions,self.goal)

    def next_target(self,target,action):
        return (target+.025*action).clamp(0,1)

    def reward_terms(self,x,x1,action,goal):
        _,_,p,r1,_,_ = self.split(x1)
        r0=x[...,33:42].unflatten(-1,(3,3))
        rate=so3_log(r1 @ r0.transpose(-1,-2))/.02
        dist=(p-self.p0).norm(dim=-1)
        reward=rate[...,0].clamp(-3,3)-.05*rate[...,1:].norm(dim=-1).clamp(max=10)-10*(dist-.08).clamp_min(0)-.006*action.square().sum(-1)
        # Under both physical termination conditions this margin reaches drop_dist.
        drop_margin=torch.maximum(dist,self.cfg.drop_dist+.18-p[...,2])
        return reward,rate[...,0],drop_margin,None

    def step(self, action):
        x=self.state()
        target=self.target.clone()
        previous=self.sim.actions.clone()
        _,_,done,info=self.sim.step(action)
        x1=self.state()
        target1=self.target.clone()
        flags=done.bool().clone()
        bad=info['invalid'].bool().clone() | ~torch.isfinite(x1).all(-1)
        tr=dict(x0=x.nan_to_num(),x1=x1.nan_to_num(),tgt0=target,tgt1=target1,la0=previous,
                done=flags,bad=bad,goal=self.goal.flatten(1),rotation=info['rotation_toward_goal'].clone(),
                drop=info['drop'].bool().clone())
        self.sim.reset_idx(flags.nonzero(as_tuple=True)[0])
        return tr
