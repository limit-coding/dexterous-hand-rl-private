"""Capture canonical hand geometry for camera replay; the actor receives its original encoder and touch inputs."""
import argparse
from common import here,np,torch
from observe import Observe
from surface_bus import run

class CameraTrace(Observe):
    def configure(self,sim,layout):
        super().configure(sim,layout)
        assert self.names[2]=='thumb_high_ring_low'
        assert list(sim.canonical_names)==[f'right_{f}_joint_{i}' for f in ('thumb','index','middle','ring','pinky') for i in range(3)]
        ids=torch.as_tensor(layout[2],device=sim.motor_targets.device)
        self.camera_ticks=[]
        self.joints=[]
        parent=sim.post_physics_step
        def capture():
            parent()
            tick=len(self.poses)
            if 110<=tick<=500 and tick%5==0:
                self.camera_ticks.append(tick)
                self.joints.append(sim.dof_states[ids][:,sim.canonical_indices,0].detach().cpu().numpy().copy())
        sim.post_physics_step=capture
    def summarize(self,r):
        super().summarize(r)
        np.testing.assert_array_equal(self.camera_ticks,np.arange(110,501,5))
        joints=np.stack(self.joints)
        assert joints.shape==(79,self.args.n,15) and np.isfinite(joints).all()
        np.savez_compressed(here/'run'/(self.args.out+'_camera.npz'),ticks=self.camera_ticks,joints=joints,
            layout=self.layout,seed=r['seed'],condition=self.names[2],names=self.sim.canonical_names)
        r['camera_trace_hz']=10
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.n,a.steps,a.radius_mm,a.mode,a.setter=32,650,.5,'validate','spawn'
    run(a,experiment=CameraTrace(a))
