from isaacgym import gymapi,gymtorch
from common import torch

class PulseGym:
    def __init__(self,sim):
        self.backend=sim.gym
        self.force=torch.zeros_like(sim.contact_forces).contiguous()
        self.cube=self.backend.get_actor_rigid_body_index(sim.envs[0],
            self.backend.find_actor_handle(sim.envs[0],'cube'),0,gymapi.DOMAIN_ENV)
        assert self.cube==self.force.shape[1]-1
        self.remaining=self.applied=0
        self.elapsed=0.
        self.dt=self.backend.get_sim_params(sim.sim).dt
    def __getattr__(self,k):
        return getattr(self.backend,k)
    def arm(self,fx):
        assert self.applied==self.remaining==0
        self.force[:,self.cube,0]=fx
        self.remaining=round(.04/self.dt)
        assert self.remaining==8
    def simulate(self,scene):
        if self.remaining:
            assert self.backend.apply_rigid_body_force_tensors(scene,gymtorch.unwrap_tensor(self.force),None,gymapi.ENV_SPACE)
            self.remaining-=1
            self.applied+=1
            self.elapsed+=self.dt
        return self.backend.simulate(scene)
