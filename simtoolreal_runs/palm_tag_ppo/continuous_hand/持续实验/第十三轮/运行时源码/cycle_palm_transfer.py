"""Test whether the learned rhythm advantage survives removal of palm support."""
import argparse
from cycle_speed_training import CycleStudy
from palm_contact_test import configure as set_palm_contact


class PalmTransfer(CycleStudy):
    def __init__(self,args):
        super().__init__(args)
        self.options=[s for s in self.options for _ in range(2)]
        self.conditions=['original','palm_cube_pair_disabled']*2
        self.names=[f'cycle_{i//2}_{c}' for i,c in enumerate(self.conditions)]
        self.video_name=self.names[-1]

    def configure(self,sim,layout):
        set_palm_contact(sim,layout,self.conditions)
        super().configure(sim,layout)

    def summarize(self,result):
        super().summarize(result)
        for row,c in zip(result['rows'],self.conditions):
            row['contact']=c


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    args.mode='validate'
    args.previous='fusion_cyclespeed12_select'
    run(args,experiment=PalmTransfer(args))
