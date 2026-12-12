"""Compare matched PPO policies active only during the first handoff, then restore the frozen actor."""
import argparse
import math
import late_training
from common import np, torch
from late_training import WARM
from surface_bus import run
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location
spec = spec_from_file_location('palm_friction_ppo', Path(__file__).resolve().parents[1] / 'fricppo31_src/train.py')
palm_module = module_from_spec(spec)
spec.loader.exec_module(palm_module)
PalmFriction = palm_module.PalmFriction


def handoff_weight(decision):
    return max(0., min(1., (decision - 35)/5., (94 - decision)/5.))


class Handoff(PalmFriction):
    def __init__(self, args):
        super().__init__(args)
        self.names = [args.branch] if self.fit else ['reference','ordinary','recovery']
        self.video_name = self.names[-1]
        if not self.fit:
            self.models_to_test = [WARM] + [self.root / (args.prefix + '_' + b + '_iter%02d.pt'%args.final_iteration)
                                             for b in self.names[1:]]

    def configure(self, sim, layout):
        super().configure(sim, layout)
        if not self.fit:
            return
        ring = torch.zeros((100, layout.size), device=sim.motor_targets.device)
        net = torch.zeros_like(ring[0])
        chunk = torch.zeros_like(net)
        prior = torch.zeros_like(net)
        self.exposure = torch.zeros_like(net)
        self.charge = torch.zeros_like(net)
        self.extra_positive = torch.zeros_like(net)
        self.extra_negative = torch.zeros_like(net)
        self.decisions = 0
        parent = sim.post_physics_step
        tick = 0

        def measure():
            nonlocal tick
            parent()
            tick += 1
            if tick % 5 == 1:
                prior.copy_(net)
                chunk.zero_()
            dx = sim.extras['rotation_toward_goal'].nan_to_num()
            slot = (tick - 1) % 100
            net.add_(dx - ring[slot])
            ring[slot] = dx
            chunk.add_(dx)
            if not (210 < tick <= 500 and tick % 5 == 0):
                return
            self.decisions += 1
            weight = ((math.radians(45) - prior) / math.radians(30)).clamp(0,1)
            alive = self.end < 0
            credit = .20 * weight * (chunk / math.radians(3)).clamp(-1,1) * alive
            self.exposure.add_(credit.abs())
            if self.args.branch == 'recovery':
                self.trainer.rewards[-1].add_(credit)
                self.charge.add_(credit.abs())
                self.extra_positive.add_(credit.clip(min=0))
                self.extra_negative.add_((-credit).clip(min=0))
        sim.post_physics_step = measure

    def summarize(self, report):
        super().summarize(report)
        report.update(fade_last_ticks=[480,500], risk_net_deg=[15,45],
                      reward_chunk_deg=3., reward_cap=.2, branch=self.args.branch)
        if self.fit:
            assert self.decisions == 58 == report['training']['decision_steps']
            exposure = self.exposure.cpu().numpy()
            charge = self.charge.cpu().numpy()
            positive = self.extra_positive.cpu().numpy()
            negative = self.extra_negative.cpu().numpy()
            np.testing.assert_allclose(charge, positive + negative, atol=1.e-5)
            assert exposure.max() > 0 and exposure.max() <= .201 * self.decisions
            np.testing.assert_allclose(charge, exposure if self.args.branch == 'recovery' else 0., atol=1.e-7)
            report.update(exposure=exposure.tolist(), charge=charge.tolist(), positive=positive.tolist(), negative=negative.tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('seed','steps','n','iteration','final-iteration'):
        parser.add_argument('--'+arg, type=int, default=0)
    for arg in ('domain','prefix','branch','mode','out'):
        parser.add_argument('--'+arg, required=True)
    a = parser.parse_args()
    a.radius_mm, a.mm, a.setter, a.variant = .5, 4, 'spawn', 'continued'
    a.arm = 'guard' if a.mode == 'fit' else 'compare'
    assert a.mode == 'validate' or (a.mode == 'fit' and a.domain == 'normal' and a.steps == 500)
    assert [handoff_weight(i) for i in (35,36,40,89,90,93,94,594)] == [0,.2,1,1,.8,.2,0,0]
    late_training.mix_weight = handoff_weight
    run(a, experiment=Handoff(a))
