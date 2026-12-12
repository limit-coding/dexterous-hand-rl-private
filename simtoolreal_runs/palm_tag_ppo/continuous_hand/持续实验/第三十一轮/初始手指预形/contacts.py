"""Log the early delivered and instantaneous pad forces and actual cube motion for every start."""
import argparse
from common import here,np,torch
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('preshape31_trial',Path(__file__).resolve().with_name('trial.py'))
module=module_from_spec(spec)
spec.loader.exec_module(module)
Preshape=module.Preshape
from surface_bus import run

class Capture(Preshape):
    def __init__(self,a):
        super().__init__(a)
        self.received=[]
        self.recent=[]
        self.angles=[]
        self.ended=[]
        self.actor=[]
    def sample_touch(self,t,raw):
        y=super().sample_touch(t,raw)
        if t<=220:
            ids=self.layout.ravel()
            self.received.append(y[ids,-1,-5:].detach().cpu().numpy().copy())
            self.recent.append(self.history[t%self.depth,ids].detach().cpu().numpy().copy())
        return y
    def configure(self,sim,layout):
        super().configure(sim,layout)
        prev=sim.post_physics_step
        def capture():
            prev()
            if len(self.angles)<220:
                ids=layout.ravel()
                self.angles.append(sim.extras['rotation_toward_goal'][ids].cpu().numpy().copy())
                ended=sim.reset_buf.bool()|sim.extras['invalid'].bool()|sim.extras['drop'].bool()
                self.ended.append(ended[ids].cpu().numpy().copy())
        sim.post_physics_step=capture
    def controller(self,params,device,weights,layout,entry):
        ctrl=super().controller(params,device,weights,layout,entry)
        np.testing.assert_array_equal(ctrl.ids[1].cpu().numpy(),layout.ravel())
        def snapshot(module,inputs):
            if ctrl.t+30<=220:
                self.actor.append(inputs[0].detach().cpu().numpy().copy())
        ctrl.models[1].actor.register_forward_pre_hook(snapshot)
        return ctrl
    def summarize(self,r):
        super().summarize(r)
        x=np.array(self.actor)
        obs=np.array(self.received)
        ticks=np.arange(30,221,5)
        assert len(obs)==221 and len(self.angles)==220 and len(x)==len(ticks)
        np.testing.assert_allclose(x[:,:,14:19],obs[ticks],atol=1.e-6)
        np.savez_compressed(here/'run'/(self.args.out+'_sensors.npz'),received=obs,instant=self.recent,dx=self.angles,
            ended=self.ended,actor=x,ticks=ticks,seed=self.args.seed,layout=self.layout)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['seed','n','steps']:p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.mode,a.setter,a.radius_mm='validate','spawn',.5
    run(a,experiment=Capture(a))
