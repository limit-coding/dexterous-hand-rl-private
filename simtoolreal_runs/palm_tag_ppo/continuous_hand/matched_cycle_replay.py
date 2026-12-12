"""Run a frozen cycle in identical numbered environments in separate PhysX instances."""
import argparse
import json
from common import here
from cycle_speed_training import CycleStudy


class FixedCycle(CycleStudy):
    def __init__(self,args):
        self.args = args
        selected=json.loads((here/'run/fusion_cyclespeed12_select.json').read_text())
        assert selected['seed'] != args.seed
        chosen=max(selected['rows'][1:],key=lambda row:row['utility'])['setting']
        self.options=[chosen if args.cycle else [0.,.25]]
        self.names=[f'cycle_{args.cycle}']
        self.video_name=self.names[0]


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--cycle',type=int,choices=(0,1),required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--n',type=int,default=144)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--radius-mm',type=float,default=.5)
    args=p.parse_args()
    args.mode='same_lane'
    args.previous='fusion_cyclespeed12_select'
    run(args,experiment=FixedCycle(args))
