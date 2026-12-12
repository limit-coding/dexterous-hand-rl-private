"""One world-frame axis per episode. Inherited hand and cube match the stage-2 model."""
import math

from isaacgym import gymapi
import torch
from isaacgymenvs.tasks.gmh15_cube import GMH15Cube
from isaacgymenvs.tasks.gmh15_cube_terms import quat_conjugate, quat_multiply


def world_increment(before, after):
    delta = quat_multiply(after, quat_conjugate(before))
    delta = torch.where(delta[:, 3:] < 0, -delta, delta)
    sine = delta[:, :3].norm(dim=1, keepdim=True)
    return delta[:, :3] * (2 * torch.atan2(sine, delta[:, 3:]) / sine.clamp_min(1e-9))


class EpisodeAxis(GMH15Cube):
    def __init__(self, cfg, *args, **kwargs):
        self.trial_angles = cfg['env'].get('trialAngles')
        self.encode_angle = cfg['env'].get('encodeAngle', True)
        super().__init__(cfg, *args, **kwargs)
        self.window = round(2 / self.control_dt)
        self.history = torch.zeros((self.window, self.num_envs, 3), device=self.device)
        self.recent = torch.zeros_like(self.goal_axis)
        self.cursor = 0

    def reset_idx(self, ids):
        if not len(ids):
            return
        if not hasattr(self, 'episode_axis'):
            self.episode_axis = torch.zeros_like(self.goal_axis)
        if self.trial_angles is None:
            deg = 5 * (torch.randint(3, (len(ids),), device=self.device) - 1)
        else:
            options = self.tensor(self.trial_angles)
            deg = options[ids % len(options)]
        rad = torch.deg2rad(deg.float())
        self.episode_axis[ids] = torch.stack((rad.cos(), rad.sin(), torch.zeros_like(rad)), dim=1)
        super().reset_idx(ids)
        if hasattr(self, 'history'):
            self.history[:, ids] = 0
            self.recent[ids] = 0

    def sample_goal(self, ids, axis=None, degrees=None):
        super().sample_goal(ids, self.episode_axis[ids], degrees)

    def compute_observations(self):
        super().compute_observations()
        if self.encode_angle:
            # Cube size is constant. Retain its nominal value for +X and use one
            # redundant size channel for the signed command, preserving checkpoint dimensions.
            command = .054 + .10 * self.episode_axis[:, 1]
            self.obs_buf[:, 114] = command
            self.states_buf[:, 114] = command

    def post_physics_step(self):
        previous = self.prev_cube_quat.clone()
        super().post_physics_step()
        inc = world_increment(previous, self.prev_cube_quat).nan_to_num()
        oldest = self.history[self.cursor]
        self.recent.add_(inc - oldest)
        oldest.copy_(inc)
        self.cursor = (self.cursor + 1) % self.window
        forward = (self.recent * self.episode_axis).sum(1)
        progress = (forward / math.radians(80)).clamp(0, 1)
        lateral = self.recent - forward[:, None] * self.episode_axis
        error = torch.atan2(lateral.norm(dim=1), forward)
        info = self.extras
        held = (self.contact_forces[:, self.tip_indices].norm(dim=-1) > .05).any(1)
        eligible = held & ~info['drop'].bool() & ~info['invalid'].bool() & (self.progress_buf >= self.window)
        sustained = 20 * progress * eligible
        aligned = 65 * torch.exp(-error / math.radians(8)) * progress * eligible
        self.rew_buf.add_(sustained + aligned)
        terms = info['episode_cumulative']
        terms.update(progress_window=sustained, axis_tracking=aligned, reward_total=self.rew_buf.clone())
