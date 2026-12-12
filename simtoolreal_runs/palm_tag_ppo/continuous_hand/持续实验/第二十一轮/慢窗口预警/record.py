"""Capture exactly what the tuned actor read ahead of a possible two-second slowdown."""
import argparse
import hashlib
import json
from pathlib import Path

from common import here, np, torch
from pad_ppo_transfer import PadResidual, Transfer
from residual_ppo import Policy
from spawn_bus import run
from spawn_fixture import FreeStart

source = Path(__file__).resolve().parent


class Recorder(FreeStart):
    def __init__(self, args):
        super().__init__(args)
        self.indices = [self.indices[1]]
        self.arms = [(3, 'scan')]
        self.names = ['tuned_scan']
        self.video_name = self.names[0]
        args.fixture_xyz_mm = [self.placements[self.indices[0]]['shift_mm']]
        assert args.fixture_xyz_mm == [[-.6, 6.6, 5.1]]
        selection = json.loads((source / 'selection.json').read_text())
        self.iteration = max(selection['ranking'][1:], key=lambda row: row['score'])['iteration']
        assert self.iteration == 12 and selection['seed'] != args.seed
        self.frames = []
        self.decision_ticks = []

    def configure(self, sim, layout):
        Transfer.configure(self, sim, layout)
        previous = sim.post_physics_step
        end = torch.full((layout.size,), -1, dtype=torch.long, device=sim.motor_targets.device)
        self.first_end = end
        self.invalid = torch.zeros_like(end, dtype=torch.bool)
        tick = 0

        def record_end():
            nonlocal tick
            previous()
            tick += 1
            stopped = sim.reset_buf.bool() | sim.extras['drop'].bool() | sim.extras['invalid'].bool()
            self.invalid |= (end < 0) & sim.extras['invalid'].bool()
            end[(end < 0) & stopped] = tick

        sim.post_physics_step = record_end

    def controller(self, params, device, weights, layout, entry):
        path = source / 'fusion_spawnppo18_iter12.pt'
        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        ckpt = torch.load(path, map_location=device)
        assert ckpt['iteration'] == self.iteration
        policy = Policy().to(device).eval()
        policy.load_state_dict(ckpt['model'])
        params[:, 7] += entry[0]
        params[:, 8] += entry[1]
        self.control = PadResidual(params, device, weights, {1: policy}, layout, [(1,'scan')], None,
                                   np.tile(self.warp, (len(params), 1)))
        np.testing.assert_array_equal(self.control.ids[1].cpu().numpy(), layout[0])

        def observe(module, inputs):
            tick = self.control.t + 30
            assert tick % 5 == 0 and len(inputs) == 1
            self.decision_ticks.append(tick)
            self.frames.append(inputs[0].detach().cpu().numpy().copy())

        policy.actor.register_forward_pre_hook(observe)
        return self.control

    def summarize(self, result):
        super().summarize(result)
        ticks = np.asarray(self.decision_ticks)
        np.testing.assert_array_equal(ticks, np.arange(30, self.args.steps, 5))
        x = np.asarray(self.frames)
        assert x.shape == (len(ticks), self.args.n, 37) and np.isfinite(x).all()
        end = self.first_end[self.layout[0]].cpu().numpy()
        row = result['rows'][0]
        invalid = self.invalid[self.layout[0]].cpu().numpy()
        if 'invalid' in row:
            np.testing.assert_array_equal(invalid, row['invalid'])
        np.testing.assert_array_equal(end >= 0, np.logical_or(row['drops'], invalid))
        np.savez_compressed(here/'run'/(self.args.out+'_decisions.npz'), x=x, ticks=ticks, first_end=end,
                            seed=self.args.seed, sha256=self.digest, layout=self.layout)
        result['decision_frames'] = len(ticks)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.mode='validate'
    a.setter='spawn'
    a.radius_mm=.5
    run(a,experiment=Recorder(a))
