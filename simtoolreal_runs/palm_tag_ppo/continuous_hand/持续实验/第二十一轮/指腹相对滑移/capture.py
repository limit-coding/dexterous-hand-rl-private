"""Record fingertip and cube rigid poses at each step under the four pad materials."""
import argparse
from common import here, np, torch
from pad_sweep import Sweep
from surface_bus import run


class SlipCapture(Sweep):
    def configure(self, sim, layout):
        super().configure(sim, layout)
        parent = sim.post_physics_step
        ordered = torch.as_tensor(layout.ravel(), device=sim.root_states.device)
        sample_names = ('pose','pads','joints','raw_force','held_force','target','drop')
        records = {key: [] for key in sample_names}
        def collect():
            parent()
            state = sim.rigid_states[:, sim.pad_indices, :7]
            values = [sim.root_states[:,1,:7], state, sim.dof_states[:,sim.canonical_indices,0],
                      sim.contact_forces[:,sim.pad_indices].norm(dim=-1), self.held.expm1(), sim.motor_targets,
                      sim.extras['drop'].bool()]
            for name, value in zip(sample_names, values):
                arr = value[ordered].detach().cpu().numpy()
                records[name].append(arr.reshape(*layout.shape,*arr.shape[1:]).copy())
            if len(records['pose']) == self.args.steps:
                np.savez_compressed(here/'run'/(self.args.out+'_contacts.npz'), **records, seed=self.args.seed,
                                    arms=self.names, layout=layout, model_hashes=self.hashes)
        sim.post_physics_step=collect


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.steps=210; a.mode='validate'; a.radius_mm=.5; a.setter='spawn'
    run(a,experiment=SlipCapture(a))
