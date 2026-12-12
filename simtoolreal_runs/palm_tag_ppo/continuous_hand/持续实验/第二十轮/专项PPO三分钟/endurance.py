"""Hold the physically selected pose and slow bus fixed for three-minute PPO comparisons."""
import argparse
import hashlib

from spawn_bus import run
from train_at_fixture import ReleasePPO


class Endurance(ReleasePPO):
    def __init__(self, args):
        super().__init__(args)
        self.arms = [(0, 'scan'), (1, 'scan')]
        self.names = ['parent_scan', 'fixture_scan']
        self.video_name = 'fixture_scan'
        args.fixture_xyz_mm = [self.position, self.position]

    def summarize(self, result):
        super().summarize(result)
        result.update(compared_iterations=self.candidates, compared_sha256=[
            hashlib.sha256(self.checkpoint(i).read_bytes()).hexdigest() for i in self.candidates
        ])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--n', type=int, required=True)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    args.prefix = 'fusion_spawnppo18'
    args.iteration = 0
    args.mode = 'validate'
    args.radius_mm = .5
    args.endurance = args.steps == 9000
    assert args.steps in (210, 9000)
    run(args, experiment=Endurance(args))
