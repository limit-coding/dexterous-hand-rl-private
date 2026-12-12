"""Absolute world-X command cycle, referenced to the reset orientation."""
from isaacgym import gymapi
import torch
from isaacgymenvs.tasks.gmh15_cube import GMH15Cube
from isaacgymenvs.tasks.gmh15_cube_terms import (
    axis_angle_quat, quat_multiply, chordal_error, geodesic_angle,
)

TARGETS = (30., 0., -30., 0.)
SIGNS = (1., -1., -1., 1.)


class SymmetricCycle(GMH15Cube):
    def reset_idx(self, ids):
        if not len(ids):
            return
        if not hasattr(self, 'waypoint'):
            self.waypoint = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self.origin = torch.zeros_like(self.goal_quat)
            self.target_degs = self.tensor(TARGETS)
            self.signs = self.tensor(SIGNS)
        self.waypoint[ids] = 0
        super().reset_idx(ids)

    def sample_goal(self, ids, axis=None, degrees=None):
        if not len(ids):
            return
        current = self.root_states[ids, 1, 3:7]
        first = ids[self.waypoint[ids] == 0]
        self.origin[first] = self.root_states[first, 1, 3:7]
        phase = self.waypoint[ids] % 4
        x = torch.zeros_like(self.goal_axis[ids])
        x[:, 0] = 1.
        target = quat_multiply(axis_angle_quat(x, torch.deg2rad(self.target_degs[phase])), self.origin[ids])
        self.goal_quat[ids] = torch.nn.functional.normalize(target, dim=-1)
        self.goal_axis[ids] = self.signs[phase, None] * x
        self.goal_position[ids] = self.cube_position
        self.hold[ids] = 0
        self.goal_reset[ids] = False
        self.prev_chord[ids] = chordal_error(current, self.goal_quat[ids])
        self.angle_error[ids] = geodesic_angle(current, self.goal_quat[ids])
        self.closest_keypoint[ids] = self.keypoint_distance()[ids]
        self.waypoint[ids] += 1
