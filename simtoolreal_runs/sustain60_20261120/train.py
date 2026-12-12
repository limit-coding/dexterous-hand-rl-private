"""Continue the measured-seven policy on 60-second, fixed-axis episodes."""
import math
import runpy
from isaacgym import gymapi
import torch
from isaacgymenvs.tasks import isaacgym_task_map
from isaacgymenvs.tasks.gmh15_cube import GMH15Cube


class SustainedSpin(GMH15Cube):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.window = round(2.0 / self.control_dt)
        self.angle_history = torch.zeros((self.window, self.num_envs), device=self.device)
        self.window_angle = torch.zeros(self.num_envs, device=self.device)
        self.cursor = 0

    def reset_idx(self, ids):
        super().reset_idx(ids)
        if hasattr(self, "angle_history") and len(ids):
            self.angle_history[:, ids] = 0
            self.window_angle[ids] = 0

    def post_physics_step(self):
        super().post_physics_step()
        delta = self.extras["rotation_toward_goal"].nan_to_num()
        position = self.root_states[:, 1, :3]
        near = (position - self.cube_position).norm(dim=-1) < self.spin_radius
        delta = torch.where(near, delta, torch.zeros_like(delta))
        oldest = self.angle_history[self.cursor]
        self.window_angle.add_(delta - oldest)
        oldest.copy_(delta)
        self.cursor = (self.cursor + 1) % self.window
        # Keep short finger exchanges possible while rewarding progress over two seconds.
        # Positive-only bonus avoids creating an incentive to end stalled episodes.
        ratio = (self.window_angle / math.radians(30.0)).clamp(0.0, 1.0)
        active = (self.progress_buf >= self.window) & ~self.reset_buf.bool() & near
        bonus = torch.where(active, 12.0 * ratio, torch.zeros_like(ratio))
        self.rew_buf.add_(bonus)
        self.extras["episode_cumulative"]["sustained_spin_bonus"] = bonus
        self.extras["episode_cumulative"]["reward_total"] = self.rew_buf.clone()


isaacgym_task_map["GMH15Cube"] = SustainedSpin
runpy.run_module("isaacgymenvs.train", run_name="__main__")
