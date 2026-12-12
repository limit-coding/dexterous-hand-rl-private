"""Replay the unchanged phase-dependent deployment policy under high support friction."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from common import here,np
from anatomy import anatomical_groups
from width_guard import GuardPPO
from surface_bus import run

folder=Path(__file__).resolve().parent
spec=spec_from_file_location('friction31_ppo',folder.parent/'fricppo31_src/train.py')
trained=module_from_spec(spec)
spec.loader.exec_module(trained)

class High(trained.PalmFriction):
    def configure(self,sim,layout):
        GuardPPO.configure(self,sim,layout)
        assert np.all(np.load(os.environ['GMH15_PAIR_MODE'])==3)
        self.checked=[]
        for lanes in layout:
            for i in lanes:
                env=sim.envs[i];gym=sim.gym
                h,c=[gym.find_actor_handle(env,n) for n in ('gmh15','cube')]
                hp=gym.get_actor_rigid_shape_properties(env,h);cp=gym.get_actor_rigid_shape_properties(env,c)
                groups=anatomical_groups(sim.pad_body_names,gym.get_actor_rigid_body_shape_indices(env,h))
                expected=np.full(len(hp),.8)
                for g,mu in zip(groups,[1.2,.65,.5,.5,.35,.5,.8]):expected[list(g)]=mu
                np.testing.assert_allclose([x.friction for x in hp],expected,atol=1.e-6)
                np.testing.assert_allclose([x.friction for x in cp],[.8,1.2],atol=1.e-6)
                for j,hp_j in enumerate(hp):
                    assert [k for k,v in enumerate(cp) if not hp_j.filter&v.filter]==[int(j in groups[0])]
            self.checked.append(len(lanes))
    def summarize(self,r):
        GuardPPO.summarize(self,r)
        assert r['guard_cost_max']==0
        assert [i['sha256'] for i in self.used]==json.loads((folder/'hashes.json').read_text())
        r.update(high_pair=[1.2,1.2],finger_mu=[.65,.5,.5,.35,.5],readback_envs=self.checked,
            coupon_hash=hashlib.sha256((here/'run/fusion_highmu32_coupon.json').read_bytes()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('n','steps','seed'):p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.mode,a.arm,a.domain,a.prefix='validate','compare','high','fusion_fricppo31'
    a.variant,a.setter,a.radius_mm,a.mm='continued','spawn',.5,4
    a.iteration,a.final_iteration=0,6
    assert all(json.loads((here/'run/fusion_highmu32_coupon.json').read_text())['checks'].values())
    run(a,experiment=High(a))
