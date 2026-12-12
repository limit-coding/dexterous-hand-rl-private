"""Record exactly the executed fused actor inputs while scanning matched fingertip materials."""
import argparse
import importlib.util
from pathlib import Path
from common import here, np, torch
from surface_bus import run

src=Path(__file__).resolve().parent.parent/'uneven27_src/experiment.py'
spec=importlib.util.spec_from_file_location('existing_uneven',src)
uneven=importlib.util.module_from_spec(spec)
spec.loader.exec_module(uneven)

class Observe(uneven.Uneven):
    def __init__(self,args):
        super().__init__(args)
        for k in ['groups','names','materials','indices','arms']:
            setattr(self,k,getattr(self,k)[:3])
        self.video_name=self.names[-1]
        args.fixture_xyz_mm=args.fixture_xyz_mm[:3]
        args.coefficients=args.coefficients[:3]
        self.poses,self.inputs,self.ticks=[],[],[]

    def configure(self,sim,layout):
        super().configure(sim,layout)
        previous=sim.post_physics_step
        order=torch.as_tensor(layout.ravel(),device=sim.motor_targets.device)
        self.ended=torch.full_like(self.first_drop,-1)
        def capture():
            previous()
            done=sim.reset_buf.bool()|sim.extras['drop'].bool()|sim.extras['invalid'].bool()
            self.ended[(self.ended<0)&done]=len(self.poses)+1
            self.poses.append(sim.root_states[order,1,:7].detach().cpu().numpy().copy())
        sim.post_physics_step=capture

    def controller(self,params,device,weights,layout,entry):
        ctrl=super().controller(params,device,weights,layout,entry)
        np.testing.assert_array_equal(ctrl.ids[1].cpu().numpy(),layout.ravel())
        def capture(module,inputs):
            assert len(self.poses)==ctrl.t+30
            self.ticks.append(len(self.poses))
            self.inputs.append(inputs[0].detach().cpu().numpy().copy())
        ctrl.models[1].actor.register_forward_pre_hook(capture)
        return ctrl

    def summarize(self,result):
        super().summarize(result)
        np.testing.assert_array_equal(self.ticks,np.arange(30,self.args.steps,5))
        end=self.ended[self.layout.ravel()].cpu().numpy()
        drop=np.concatenate([r['first_drop_tick'] for r in result['rows']])
        np.testing.assert_array_equal(end,drop)
        output=here/'run'/(self.args.out+'_hand.npz')
        tmp=output.with_suffix('.partial')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream,seed=self.args.seed,names=self.names,layout=self.layout,ticks=self.ticks,
                                x=np.stack(self.inputs),pose=np.stack(self.poses),end=end)
        tmp.replace(output)
        result['observed_decisions']=len(self.ticks)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['seed','n','steps']:
        p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.radius_mm,a.mode,a.setter=.5,'validate','spawn'
    assert a.steps==650
    run(a,experiment=Observe(a))
