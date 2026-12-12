"""Isolated training entry point for the GMH15 cone of continuous rotation axes."""
import runpy
from isaacgym import gymapi
import math
import torch
from isaacgymenvs.tasks.gmh15_cube_terms import quat_conjugate, quat_multiply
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

    def reset_idx(self, ids):
        super().reset_idx(ids)
        if hasattr(self, "filtered_rotation"):
            self.filtered_rotation[ids] = 0

    def post_physics_step(self):
        previous = self.prev_cube_quat.clone()
        command = self.goal_axis.clone()
        super().post_physics_step()

        # Track the world-frame rotation measured from poses across contact changes.
        delta = quat_multiply(self.prev_cube_quat, quat_conjugate(previous))
        delta = torch.where(delta[:, 3:] < 0, -delta, delta)
        sine = delta[:, :3].norm(dim=1, keepdim=True)
        angle = 2 * torch.atan2(sine, delta[:, 3:])
        increment = (delta[:, :3] * angle / sine.clamp_min(1e-9)).nan_to_num()
        if not hasattr(self, "filtered_rotation"):
            self.filtered_rotation = torch.zeros_like(increment)
        self.filtered_rotation.lerp_(increment, 1 - math.exp(-self.control_dt / 0.25))
        along = (self.filtered_rotation * command).sum(dim=1, keepdim=True)
        transverse = self.filtered_rotation - along * command
        cost = self.cfg["env"]["crossAxisScale"] * transverse.norm(dim=1).clamp_max(0.05)
        cost = cost.masked_fill(self.reset_buf.bool(), 0)
        self.rew_buf.sub_(cost)
        diagnostics = self.extras["episode_cumulative"]
        diagnostics["off_axis_cost"] = -cost
        diagnostics["reward_total"] = self.rew_buf.clone()
        ids = ((self.progress_buf == self.max_episode_length // 2) & ~self.reset_buf.bool()).nonzero(as_tuple=True)[0]
        if len(ids):
            self.filtered_rotation[ids] = 0
            self.sample_goal(ids, self.draw_axes(ids))
            self.compute_observations()


isaacgym_task_map["GMH15Cube"] = ConeCube
runpy.run_module("isaacgymenvs.train", run_name="__main__")
