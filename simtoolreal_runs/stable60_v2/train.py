"""Long in-hand spin, scored where the cube is actually held during a finger gait."""
import math
import runpy
from isaacgym import gymapi
import torch
from isaacgymenvs.tasks import isaacgym_task_map
from isaacgymenvs.tasks.gmh15_cube import GMH15Cube

class LongSpin(GMH15Cube):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.window=round(2/self.control_dt)
        self.hist=torch.zeros((self.window,self.num_envs),device=self.device)
        self.recent=torch.zeros(self.num_envs,device=self.device)
        self.cursor=0

    def reset_idx(self,ids):
        super().reset_idx(ids)
        if hasattr(self,'hist') and len(ids):
            self.hist[:,ids]=0
            self.recent[ids]=0

    def post_physics_step(self):
        super().post_physics_step()
        info=self.extras
        delta=info['rotation_toward_goal'].nan_to_num()
        oldest=self.hist[self.cursor]
        self.recent.add_(delta-oldest)
        oldest.copy_(delta)
        self.cursor=(self.cursor+1)%self.window
        held=(self.contact_forces[:,self.tip_indices].norm(dim=-1)>.05).any(-1)
        alive=~info['drop'].bool() & ~info['invalid'].bool()
        # Slightly above the 6 turns/min gate; retain gradient after the first 15 degrees.
        progress=(self.recent/math.radians(80)).clamp(0,1)
        progress*=held & alive & (self.progress_buf>=self.window)
        bonus=20.*progress
        self.rew_buf.add_(bonus)
        info['episode_cumulative']['progress_window']=bonus
        info['episode_cumulative']['reward_total']=self.rew_buf.clone()

isaacgym_task_map['GMH15Cube']=LongSpin
runpy.run_module('isaacgymenvs.train',run_name='__main__')
