"""Hold new rhythm and SDK fingertip timing fixed while testing a frozen PPO residual."""
import argparse
from pad_endurance_bus import run
from pad_ppo_transfer import Transfer


class ScanEndurance(Transfer):
    def __init__(self, args):
        super().__init__(args)
        self.arms = [(1, 'scan'), (3, 'scan')]
        self.names = ['ppo_0_warp_1_scan', 'ppo_20_warp_1_scan']
        self.video_name = self.names[1]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--radius-mm', type=float, required=True)
    p.add_argument('--steps', type=int, choices=(210, 9000), required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    args.endurance = args.steps == 9000
    run(args, experiment=ScanEndurance(args))
