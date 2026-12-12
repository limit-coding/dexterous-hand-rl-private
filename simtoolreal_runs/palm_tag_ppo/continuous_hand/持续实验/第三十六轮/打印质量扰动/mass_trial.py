"""Vary the rigid cube's mass and all principal moments together, without changing the 54-mm shell or contacts."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import late_training
import surface_bus
from handoff import Handoff,handoff_weight

class MassTrial(Handoff):
    def configure(self,sim,layout):
        super().configure(sim,layout)
        source=json.loads((Path('run')/'printed_cube_inertia.json').read_text())
        m=.001*source['slicer_mass_g']*self.args.scale
        inertia=m*.054**2/6*np.array(source['diag_ratios_to_uniform'])
        self.actual=[]
        for ids in layout:
            for lane in ids:
                env=sim.envs[lane]
                handle=sim.gym.find_actor_handle(env,'cube')
                props=sim.gym.get_actor_rigid_body_properties(env,handle)
                assert len(props)==1
                b=props[0]
                body=[b.mass,b.inertia.x.x,b.inertia.y.y,b.inertia.z.z,b.com.x,b.com.y,b.com.z]
                np.testing.assert_allclose(body,[m,*inertia,0,0,0],atol=1.e-8,rtol=1.e-5)
                self.actual.append(body)
    def summarize(self,r):
        super().summarize(r)
        vals=np.array(self.actual)
        r.update(mass_inertia_scale=self.args.scale,body_readback_min=vals.min(0).tolist(),
                 body_readback_max=vals.max(0).tolist(),body_readback_count=len(vals))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('n','steps','seed'):p.add_argument('--'+key,type=int,required=True)
    p.add_argument('--scale',type=float,choices=[.85,1.,1.15],required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.domain,a.prefix,a.iteration,a.final_iteration,a.branch='normal','fusion_handoff34',0,6,'compare'
    a.mode,a.setter,a.variant,a.arm,a.mm,a.radius_mm='validate','spawn','continued','compare',4,.5
    manifest=json.loads((Path(__file__).parent/'models.json').read_text())
    for branch,sha in manifest.items():
        assert hashlib.sha256(Path(f'run/fusion_handoff34_{branch}_iter06.pt').read_bytes()).hexdigest()==sha
    original=surface_bus.set_cube_dynamics
    calls=[]
    def scaled(sim,layout,masses,inertias):
        assert not calls and len(layout)==1 and len(masses)==len(inertias)==1
        calls.append(len(layout[0]))
        return original(sim,layout,[masses[0]*a.scale],[np.asarray(inertias[0])*a.scale])
    surface_bus.set_cube_dynamics=scaled
    late_training.mix_weight=handoff_weight
    surface_bus.run(a,experiment=MassTrial(a))
    assert calls==[3*a.n]
