"""Store exactly the deployed hand observation immediately before each 100 ms control decision."""
import argparse
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from common import here,np,torch
import functools
import surface_bus
from surface_bus import run
base=Path(__file__).resolve().parent.parent
spec=spec_from_file_location('friction32_trial',base/'friction31_src/trial.py')
module=module_from_spec(spec)
spec.loader.exec_module(module)

class Capture(module.SplitTrial):
    def __init__(self,args):
        super().__init__(args)
        self.inputs=[]
        self.observed=[]
        self.ticks=[]
    def configure(self,sim,layout):
        super().configure(sim,layout)
        self.end=torch.full((layout.size,),-1,dtype=torch.long,device=sim.motor_targets.device)
        self.bad=torch.zeros_like(self.end,dtype=torch.bool)
        parent=sim.post_physics_step
        tick=0
        def observe_end():
            nonlocal tick
            parent()
            tick+=1
            live=self.end<0
            invalid=sim.extras['invalid'].bool()
            self.bad.logical_or_(live&invalid)
            self.end[live&(sim.reset_buf.bool()|sim.extras['drop'].bool()|invalid)]=tick
        sim.post_physics_step=observe_end
    def controller(self,params,device,weights,layout,entry):
        ctrl=super().controller(params,device,weights,layout,entry)
        np.testing.assert_array_equal(ctrl.ids[1].cpu().numpy(),layout.ravel())
        def hook(net,inputs):
            tick=ctrl.t+30
            if tick>=600:
                self.ticks.append(tick)
                self.inputs.append(inputs[0].detach().cpu().numpy().copy())
        ctrl.models[1].actor.register_forward_pre_hook(hook)
        return ctrl
    def sample_touch(self,t,raw):
        received=super().sample_touch(t,raw)
        if t>=600 and t<self.args.steps and t%5==0:
            self.observed.append(received[self.layout.ravel(),-1,-5:].detach().cpu().numpy().copy())
        return received
    def summarize(self,r):
        super().summarize(r)
        for row,ids in zip(r['rows'],self.layout):
            row['invalid']=self.bad[ids].cpu().numpy().tolist()
            row['first_end_tick']=self.end[ids].cpu().numpy().tolist()
        x=np.array(self.inputs)
        ticks=np.asarray(self.ticks)
        np.testing.assert_array_equal(ticks,np.arange(600,self.args.steps,5))
        np.testing.assert_allclose(x[:,:,14:19],np.asarray(self.observed),atol=1e-6)
        assert x.shape==(len(ticks),self.layout.size,37) and np.isfinite(x).all()
        np.savez_compressed(here/'run'/(self.args.out+'_actor.npz'),x=x,ticks=ticks,layout=self.layout,seed=self.args.seed)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for field in ('seed','n','steps'):p.add_argument('--'+field,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.mode,a.setter,a.radius_mm='validate','spawn',.5
    surface_bus.compare=functools.partial(surface_bus.compare,trace_stride=1)
    run(a,experiment=Capture(a))
