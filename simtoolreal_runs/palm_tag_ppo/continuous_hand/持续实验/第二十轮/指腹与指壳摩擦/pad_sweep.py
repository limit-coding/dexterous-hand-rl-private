"""Compare two frozen encoder-plus-pad policies over four fingertip friction values."""
import argparse
import hashlib
import json

from common import here, np, torch
from finger_trial import FingerTrial
from pad_ppo_transfer import PadResidual
from residual_ppo import Policy
from surface_bus import run


class Sweep(FingerTrial):
    def __init__(self, args):
        super().__init__(args)
        choice = json.loads((here/'run/fusion_spawnppo18_select.json').read_text())
        iteration = max(choice['ranking'][1:], key=lambda r: r['score'])['iteration']
        assert iteration == 12 and args.seed != choice['seed']
        self.models = [('parent', self.iteration, here/'run/fusion_residualppo13_iter20.pt'),
                       ('tuned', iteration, here/'run/fusion_spawnppo18_iter12.pt')]
        self.hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for _, _, path in self.models]
        assert self.hashes[0] == choice['parent_sha256']
        groups = [(mu, i) for mu in (.8, .5, .3, .1) for i in range(2)]
        self.materials = [(.1, mu, .8) for mu, _ in groups]
        self.which = [i for _, i in groups]
        self.indices = [self.indices[0]] * len(groups)
        self.arms = [(3, 'scan')] * len(groups)
        self.names = ['pad%d_%s' % (round(10*mu), self.models[i][0]) for mu, i in groups]
        self.video_name = 'pad5_tuned'
        args.fixture_xyz_mm = [self.placements[i]['shift_mm'] for i in self.indices]
        args.coefficients = self.materials

    def controller(self, params, device, weights, layout, entry):
        params[:, 7] += entry[0]
        params[:, 8] += entry[1]
        models = {}
        for i, (_, iteration, path) in enumerate(self.models):
            checkpoint = torch.load(path, map_location=device)
            assert checkpoint['iteration'] == iteration
            models[i] = Policy().to(device).eval()
            models[i].load_state_dict(checkpoint['model'])
        groups = [(i, 'scan') for i in self.which]
        self.control = PadResidual(params, device, weights, models, layout, groups, None,
                                   np.tile(self.warp, (len(params), 1)))
        self.digest = self.hashes[0]
        return self.control

    def summarize(self, result):
        super().summarize(result)
        result['model_sha256'] = self.hashes
        for row, i in zip(result['rows'], self.which):
            label, iteration, _ = self.models[i]
            row.update(policy=label, ppo_iteration=iteration, checkpoint_sha256=self.hashes[i])
        # Each arm carries its own checkpoint; no single checkpoint represents the study.
        del result['checkpoint_sha256']


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    a.mode = 'validate'
    a.radius_mm = .5
    a.setter = 'spawn'
    run(a, experiment=Sweep(a))
