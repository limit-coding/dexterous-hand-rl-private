"""After a frozen 12-second start, compare identical PPO with and without a bounded short-window reward."""
import argparse
import math

from endurance import Pace, curr
from common import torch
from surface_bus import run


class Smooth(Pace):
    def __init__(self, args):
        super().__init__(args)
        self.branches = [args.branch] if self.fit else ['warm', 'ordinary', 'smooth']
        levels = [.8] if self.fit else [.8, .5]
        self.groups = [(j, slot, mu) for slot, mu in enumerate(levels) for j in range(len(self.branches))]
        self.arms = [(j, 'scan') for j, _, _ in self.groups]
        self.names = ['pad%d_%s' % (round(100*mu), self.branches[j]) for j, _, mu in self.groups]
        self.video_name = self.names[-1]
        args.fixture_xyz_mm = [self.placement] * len(self.groups)
        args.coefficients = [(.1, mu, .8) for _, _, mu in self.groups]

    def configure(self, sim, layout):
        curr.PadCurriculum.configure(self, sim, layout)
        if not self.fit:
            return
        chunk = torch.zeros_like(self.lower)
        self.reward_magnitude = torch.zeros_like(chunk)
        self.measured = 0
        tick = 0
        parent = sim.post_physics_step

        def measure():
            nonlocal tick
            parent()
            tick += 1
            if tick <= 600:
                return
            chunk.add_(sim.extras['rotation_toward_goal'].nan_to_num())
            if tick % 5 == 0:
                self.measured += 1
                if self.args.branch == 'smooth':
                    # Saturate forward credit by +3 degrees so rapid strokes cannot
                    # buy back many stationary windows. Terminal penalties stay intact.
                    extra = .18 * ((chunk - math.radians(1)) / math.radians(2)).clamp(-1, 1)
                    extra *= self.live
                    self.trainer.rewards[-1].add_(extra)
                    self.reward_magnitude.add_(extra.abs())
                chunk.zero_()
        sim.post_physics_step = measure

    def summarize(self, result):
        curr.PadCurriculum.summarize(self, result)
        result.update(frozen_seconds=12., full_mix_at=12.4, window_seconds=.1,
                      extra_reward_clip=.18, extra_reward_center_deg=1., extra_reward_half_width_deg=2.)
        if self.fit:
            assert self.measured == (self.args.steps - 600)//5
            magnitude = float(self.reward_magnitude.max())
            assert (magnitude > 0) == (self.args.branch == 'smooth')
            assert magnitude <= .1801*self.measured
            assert result['training']['frozen_decisions'] == 114
            result.update(post_landmark_decisions=self.measured, maximum_total_abs_extra_reward=magnitude)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('seed','n','steps','iteration','final-iteration'):
        parser.add_argument('--'+key,type=int,default=0)
    for key in ('mode','branch','prefix','out'):
        parser.add_argument('--'+key,required=True)
    args = parser.parse_args()
    assert ((args.mode == 'fit' and args.iteration > 0 and args.branch in ('ordinary','smooth')) or
            (args.mode == 'validate' and args.final_iteration > 0 and args.branch == 'compare'))
    args.radius_mm = .5
    run(args, experiment=Smooth(args))
