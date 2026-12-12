"""Use bilateral fingertip geometry only as a reward during the first four PPO decisions."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tempfile

from common import np, torch
from pad_ppo_transfer import PadResidual
from residual_ppo import Policy
from spawn_bus import run
from train_at_fixture import ReleasePPO

SOURCE = Path(__file__).resolve().parent
COST = .4
BASE_PREFIX = 'fusion_spawnppo18'


def selected(root, prefix, test_seed):
    data = json.loads((root / (prefix + '_select.json')).read_text())
    assert data['mode'] == 'select' and data['seed'] != test_seed
    return max(data['ranking'][1:], key=lambda row: row['score'])['iteration']


class SupportPPO(ReleasePPO):
    def __init__(self, args):
        super().__init__(args)
        assert self.position == [-.6, 6.6, 5.1]
        if args.mode == 'validate':
            self.test_models = [('parent', 20, self.checkpoint(0))]
            for label, prefix in [('base', BASE_PREFIX), ('support', args.prefix)]:
                chosen = selected(self.root, prefix, args.seed)
                self.test_models.append((label, chosen, self.root / (prefix + '_iter%02d.pt' % chosen)))
            self.candidates = list(range(3))
            self.arms = list(itertools.product(range(3), ('sync', 'scan')))
            self.settings = [(1, .25, 1.5)] * 3
            self.names = [self.test_models[i][0] + '_' + timing for i, timing in self.arms]
            self.video_name = 'support_scan'
            args.fixture_xyz_mm = [self.position] * len(self.arms)

    def controller(self, params, device, weights, layout, entry):
        if self.args.mode != 'validate':
            return super().controller(params, device, weights, layout, entry)
        models = {}
        for i, (_, iteration, path) in enumerate(self.test_models):
            ckpt = torch.load(path, map_location=device)
            assert ckpt['iteration'] == iteration
            models[i] = Policy().to(device).eval()
            models[i].load_state_dict(ckpt['model'])
        params[:, 7] += entry[0]
        params[:, 8] += entry[1]
        self.ctrl = PadResidual(params, device, weights, models, layout, self.arms, None,
                                np.tile(self.warp, (len(params), 1)))
        return self.ctrl

    def configure(self, sim, layout):
        super().configure(sim, layout)
        self.poses, self.joints, self.valid = [], [], []
        self.first_drop = torch.full((layout.size,), -1, dtype=torch.long, device=sim.motor_targets.device)
        live = torch.ones_like(self.first_drop, dtype=torch.bool)
        parent_post = sim.post_physics_step
        tick = 0

        def measured_post():
            nonlocal tick
            parent_post()
            tick += 1
            dropped = sim.extras['drop'].bool()
            self.first_drop[live & dropped] = tick
            live.logical_and_(~(sim.reset_buf.bool() | sim.extras['invalid'].bool() | dropped))
            if 31 <= tick <= 50:
                self.poses.append(sim.root_states[:, 1, :7].detach().cpu().numpy().copy())
                self.joints.append(sim.dof_states[:, sim.canonical_indices, 0].detach().cpu().numpy().copy())
                self.valid.append(live.cpu().numpy().copy())

        sim.post_physics_step = measured_post

    def summarize(self, result):
        with tempfile.TemporaryDirectory() as temp:
            trajectory = Path(temp) / 'hands.npz'
            output = Path(temp) / 'labels.npy'
            valid = np.asarray(self.valid)
            np.savez(trajectory, poses=self.poses, joints=self.joints, valid=valid)
            subprocess.run([str(SOURCE / 'geometry_env/bin/python'), str(SOURCE / 'label_frames.py'),
                            str(trajectory), str(output)], check=True)
            measured = np.load(output)
        assert measured.shape == (20, self.layout.size) and not measured[~valid].any()
        missing = valid & ~measured
        penalty = COST * missing.reshape(4, 5, -1).mean(1)
        assert np.all(penalty >= 0) and np.max(penalty) <= COST and np.any(penalty > 0)
        if self.fit:
            for i, cost in enumerate(penalty):
                reward = self.trainer.rewards[i]
                valid_decision = self.trainer.records[i][-1]
                assert not np.any(cost[~valid_decision.cpu().numpy()])
                applied = torch.as_tensor(cost, dtype=reward.dtype, device=reward.device)
                self.trainer.rewards[i] = reward - applied
        super().summarize(result)
        for ids, row in zip(self.layout, result['rows']):
            end = self.first_drop[ids].cpu().numpy()
            np.testing.assert_array_equal(end >= 0, row['drops'])
            row.update(first_drop_tick=end.tolist(), early_drop_4s2=int(((end > 0) & (end <= 210)).sum()),
                       valid_support_frames=valid[:, ids].sum(0).tolist(),
                       opposed_support_frames=measured[:, ids].sum(0).tolist())
        result.update(support_cost_per_decision=COST, support_ticks=[31, 50],
                      geometry_reference_sha256=hashlib.sha256((SOURCE / 'reference.npz').read_bytes()).hexdigest(),
                      applied_support_penalty_mean=float(penalty.sum(0).mean()) if self.fit else 0.)
        if self.args.mode == 'validate':
            for row, (i, _) in zip(result['rows'], self.arms):
                row['iteration'] = self.test_models[i][1]
            result['model_files'] = [dict(label=label, iteration=it, file=p.name,
                                          sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                                     for label, it, p in self.test_models]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--mode', choices=['fit', 'select', 'validate'], required=True)
    p.add_argument('--prefix', required=True)
    p.add_argument('--iteration', type=int, default=0)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    a.radius_mm = .5
    assert (a.mode == 'fit') == (a.iteration > 0) and (a.steps - 30) % 5 == 0
    run(a, experiment=SupportPPO(a))
