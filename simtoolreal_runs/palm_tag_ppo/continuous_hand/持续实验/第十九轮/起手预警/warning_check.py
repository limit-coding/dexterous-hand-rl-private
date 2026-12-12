import argparse
from spawn_fixture import FreeStart
from spawn_bus import run
from startup_capture import capture_decisions,observe

class WarningCheck(FreeStart):
    def configure(self,sim,layout):
        super().configure(sim,layout)
        observe(self,sim,layout)
    def controller(self,params,device,weights,layout,entry):
        ctrl=super().controller(params,device,weights,layout,entry)
        capture_decisions(ctrl,self.args,layout)
        return ctrl
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,default=192)
    a=p.parse_args()
    a.mode='validate';a.steps=210;a.setter='spawn';a.radius_mm=.5
    a.out=f'fusion_warning19_{a.seed}'
    run(a,experiment=WarningCheck(a))
