"""Three-minute, same-seed comparison using only quantized finger pads plus encoders."""
import argparse
from pad_feedback_trial import PadStudy


class Endurance(PadStudy):
    def __init__(self,args):
        super().__init__(args)
        assert self.split
        self.arms=[(0,'pad_quantized'),(1,'pad_quantized')]
        self.names=['cycle_0','cycle_1']
        self.video_name='cycle_1'


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,default=128)
    p.add_argument('--steps',type=int,default=9000)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    args.endurance=args.steps==9000
    run(args,experiment=Endurance(args))
