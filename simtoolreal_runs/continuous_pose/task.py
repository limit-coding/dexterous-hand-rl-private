"""Continuous pose commands. All targets are world-frame orientations."""
import math
from isaacgym import gymapi
import torch
from isaacgymenvs.tasks.gmh15_cube import GMH15Cube
from isaacgymenvs.tasks.gmh15_cube_terms import axis_angle_quat, quat_multiply, chordal_error, geodesic_angle


class ContinuousPose(GMH15Cube):
    def __init__(self, cfg, *args, **kwargs):
        self.mix = cfg['env'].get('poseMix', [0.7, 0.2, 0.1])
        self.eval_seed = cfg['env'].get('sequenceSeed')
        super().__init__(cfg, *args, **kwargs)

    def reset_idx(self, ids):
        if not len(ids):
            return
        if not hasattr(self, 'reference'):
            self.reference = torch.zeros_like(self.goal_quat)
            self.index = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self.mix_tensor = self.tensor(self.mix)
            if self.eval_seed is not None:
                # A lane's entire command stream is independent of progress in all other lanes.
                generator = torch.Generator(device=self.device).manual_seed(int(self.eval_seed))
                self.table = torch.randn((self.num_envs, 128, 5), generator=generator, device=self.device)
        self.reference[ids] = self.tensor([0,0,0,1])
        self.index[ids] = 0
        super().reset_idx(ids)

    def sample_goal(self, ids, axis=None, degrees=None):
        if not len(ids):
            return
        if self.eval_seed is None:
            mode = torch.multinomial(self.mix_tensor, len(ids), replacement=True)
            draw = torch.randn((len(ids), 5), device=self.device)
        else:
            mode = ids % 3
            draw = self.table[ids, self.index[ids] % self.table.shape[1]]
        axis = torch.nn.functional.normalize(draw[:, :3], dim=1)
        forward = torch.zeros_like(axis)
        forward[:, 0] = 1.
        sign = torch.where(draw[:,3:4] >= 0, 1., -1.)
        # Mixed-sign episodes always include reversals in the formal tests.
        if self.eval_seed is not None:
            sign = torch.where(self.index[ids,None] % 2 == 0, 1., -1.)
        axis = torch.where((mode == 0)[:,None], forward, axis)
        axis = torch.where((mode == 1)[:,None], forward * sign, axis)
        angle = torch.where(mode == 2, 90 + 30 * torch.tanh(draw[:,4]), 90.)
        target = quat_multiply(axis_angle_quat(axis, torch.deg2rad(angle)), self.reference[ids])
        target = torch.nn.functional.normalize(target, dim=1)
        self.reference[ids] = target
        self.index[ids] += 1
        self.goal_quat[ids] = target
        self.goal_axis[ids] = axis
        self.goal_position[ids] = self.cube_position
        self.hold[ids] = 0
        self.goal_reset[ids] = False
        self.closest_keypoint[ids] = self.keypoint_distance()[ids]
        current = self.root_states[ids,1,3:7]
        self.prev_chord[ids] = chordal_error(current,target)
        self.angle_error[ids] = geodesic_angle(current,target)
