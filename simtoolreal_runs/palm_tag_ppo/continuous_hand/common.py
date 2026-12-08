"""GMH15 spin experiment. Truth and camera objects are outside the actor interface."""
from isaacgym import gymapi
import sys
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'hand_only'))
sys.path.insert(0,str(here.parent/'adapt'))
from student import hand_frame
from shared import make, actor, RotEnv, EnvCfg

class SpinHand(nn.Module):
    def __init__(self,touch=True):
        super().__init__()
        self.touch=touch
        self.net=nn.Sequential(nn.Linear(26*4 if touch else 21*4,256),nn.LayerNorm(256),nn.SiLU(),
                               nn.Linear(256,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,7),nn.Tanh())

    def forward(self,h):
        if not self.touch:
            h=h[:,:,:21]
        return self.net(h.flatten(1))

class Hand:
    def __init__(self,sim):
        self.sim=sim
        self.frames=None
        self.force=None
        self.count=0

    def read(self):
        sim=self.sim
        if self.count%5==0:
            self.force=sim.contact_forces[:,sim.tip_indices].norm(dim=-1).clamp(max=20).log1p()
        frame=hand_frame(sim,self.force)
        if self.frames is None:
            self.frames=frame[:,None].expand(-1,11,-1).clone()
        else:
            self.frames=torch.cat((self.frames[:,1:],frame[:,None]),1)
        self.count+=1
        return self.frames[:,[0,5,8,10]]

def score(delta,drops,invalid,alive):
    cum=np.concatenate((np.zeros((1,delta.shape[1])),np.cumsum(delta.astype(float),0)))
    turns=cum[-1]/(2*np.pi)
    tail=(cum[-1]-cum[-501])/(2*np.pi)
    win=np.rad2deg(cum[100:]-cum[:-100]).min(0)
    passed=(~drops)&(~invalid)&alive&(turns>=6)&(tail>=1)&(win>=15)
    return dict(passed=passed.tolist(),turns=turns.tolist(),last10=tail.tolist(),min2=win.tolist(),
                drops=drops.tolist(),invalid=invalid.tolist())

def spin_sim(n,steps):
    """Use the same scene and control configuration on either training host."""
    import os
    if 'SPIN_CONFIG' not in os.environ:
        return RotEnv(EnvCfg(n,'cuda:0',episode_steps=steps)).sim
    from gmh15_task import GMH15Cube
    from omegaconf import OmegaConf
    from deployment.rl_player_utils import read_cfg_omegaconf
    cfg=read_cfg_omegaconf(os.environ['SPIN_CONFIG'],'cuda:0')
    OmegaConf.set_struct(cfg,False)
    cfg.task.env.update(dict(numEnvs=n,episodeLength=steps+1,goalAxis=[1,0,0],evalToleranceDegrees=5.))
    sim=GMH15Cube(OmegaConf.to_container(cfg.task,resolve=True),'cuda:0','cuda:0',-1,True)
    sim.reset()
    return sim
