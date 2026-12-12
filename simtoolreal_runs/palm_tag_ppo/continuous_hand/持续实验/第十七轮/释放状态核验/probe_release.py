import argparse
from fixture_y import Fixture
from probe_bus import run

class Probe(Fixture):
    def __init__(self,args):
        super().__init__(args)
        groups=[[0,0,0],[-1.2,8.3,6.8],[0,0,80],[60,0,60],[-60,0,60]]
        args.fixture_xyz_mm=groups
        self.arms=[(3,'scan')]*len(groups)
        self.names=[f'probe_{i}' for i in range(len(groups))]
        self.video_name=self.names[-1]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--setter',choices=('double','single','spawn'),required=True)
    args=p.parse_args()
    args.mode='smoke';args.seed=642391;args.steps=210;args.n=6;args.radius_mm=.5
    args.out='fusion_release17_'+args.setter
    run(args,experiment=Probe(args))
