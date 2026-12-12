"""Isolated training entry point for the GMH15 cone of continuous rotation axes."""
import runpy
from isaacgym import gymapi
import math
import torch
from isaacgymenvs.tasks import isaacgym_task_map
from isaacgymenvs.tasks.gmh15_cube import GMH15Cube


class ConeCube(GMH15Cube):
    def sample_goal(self, ids, axis=None, degrees=None):
        if len(ids) and axis is None:
            # Keep the commanded axis as each 15-degree waypoint is refreshed.
            direction = self.goal_axis[ids].clone()
            reset = self.progress_buf[ids] == 0
            direction[reset] = self.draw_axes(ids[reset])
            axis = direction
        super().sample_goal(ids, axis, degrees)

    def draw_axes(self, ids):
        u, azimuth = torch.rand((2, len(ids)), device=self.device)
        width = math.radians(self.cfg["env"]["coneHalfAngleDeg"])
        x = 1 - u * (1 - math.cos(width))
        r = (1 - x.square()).clamp_min(0).sqrt()
        phi = 2 * math.pi * azimuth
        axes = torch.stack([x, r * phi.cos(), r * phi.sin()], dim=1)
        axes[ids % 5 == 0] = self.tensor([1, 0, 0])
        return axes

    def post_physics_step(self):
        super().post_physics_step()
        ids = ((self.progress_buf == self.max_episode_length // 2) & ~self.reset_buf.bool()).nonzero(as_tuple=True)[0]
        if len(ids):
            self.sample_goal(ids, self.draw_axes(ids))
            self.compute_observations()


isaacgym_task_map["GMH15Cube"] = ConeCube
runpy.run_module("isaacgymenvs.train", run_name="__main__")
