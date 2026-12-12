import argparse
from angles import DEGREES, NAMES
from rates import RateTrial
from surface_bus import run

class EntryOrientation(RateTrial):
    def __init__(self, args):
        super().__init__(args)
        self.names = NAMES
        self.groups = [(.5, 1.) for _ in NAMES]
        self.materials = [(.1, .5, .8) for _ in NAMES]
        self.indices = [self.indices[0]] * len(NAMES)
        self.arms = [(3, 'scan') for _ in NAMES]
        self.video_name = NAMES[1]
        args.fixture_xyz_mm = [self.placements[i]['shift_mm'] for i in self.indices]
        args.coefficients = self.materials

    def summarize(self, result):
        super().summarize(result)
        for row, degrees in zip(result['rows'], DEGREES):
            row['initial_rot_deg'] = degrees

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('seed', 'n', 'steps'):
        parser.add_argument('--' + name, required=True, type=int)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    args.mode, args.setter, args.radius_mm = 'validate', 'spawn', .5
    run(args, experiment=EntryOrientation(args))
