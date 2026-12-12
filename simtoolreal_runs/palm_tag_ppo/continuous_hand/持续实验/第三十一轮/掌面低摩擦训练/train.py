"""PPO on the split cube: train against variable palm friction with normal support always present."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from common import here,np
from width import Margin
from width_guard import GuardPPO
from late_training import WARM
from anatomy import anatomical_groups
from surface_bus import run

class PalmFriction(Margin):
    def __init__(self,a):
        super().__init__(a)
        if self.fit:
            self.names=[a.domain]
        else:
            self.names=['reference','normal','mixed']
            self.models_to_test=[WARM]+[self.root/(a.prefix+'_'+v+'_iter%02d.pt'%a.final_iteration) for v in self.names[1:]]
        self.video_name=self.names[-1]
    def configure(self,sim,layout):
        GuardPPO.configure(self,sim,layout)
        modes=np.load(os.environ['GMH15_PAIR_MODE'])
        self.zero_count=[]
        self.dynamics=[]
        for ids in layout:
            self.zero_count.append(int(np.sum(modes[ids]==2)))
            for i in ids:
                mode=int(modes[i])
                assert mode in (1,2)
                env=sim.envs[i]
                h=sim.gym.find_actor_handle(env,'gmh15')
                c=sim.gym.find_actor_handle(env,'cube')
                hp=sim.gym.get_actor_rigid_shape_properties(env,h)
                cp=sim.gym.get_actor_rigid_shape_properties(env,c)
                assert len(cp)==2
                groups=anatomical_groups(sim.pad_body_names,sim.gym.get_actor_rigid_body_shape_indices(env,h))
                expected=np.full(len(hp),.8)
                for grp,mu in zip(groups,[0. if mode==2 else .1,.65,.5,.5,.35,.5,.8]):
                    expected[list(grp)]=mu
                np.testing.assert_allclose([p.friction for p in hp],expected,atol=1e-5)
                for j,shape in enumerate(hp):
                    palm=j in groups[0]
                    active=[k for k,v in enumerate(cp) if not (shape.filter&v.filter)]
                    assert active==[int(palm)] and abs(cp[active[0]].friction-(0. if palm and mode==2 else .8))<1e-5
                b=sim.gym.get_actor_rigid_body_properties(env,c)[0]
                self.dynamics.append([b.mass,b.inertia.x.x,b.inertia.y.y,b.inertia.z.z])
        self.readback=[len(v) for v in layout]
        np.testing.assert_allclose(self.dynamics,np.broadcast_to(self.dynamics[0],np.shape(self.dynamics)),atol=1e-8)
        count=dict(normal=0,mixed=self.args.n//2,zero=self.args.n)[self.args.domain]
        assert self.zero_count==[count]*len(layout)
    def summarize(self,r):
        GuardPPO.summarize(self,r)
        r.update(friction_domain=self.args.domain,normal_support=True,zero_friction_counts=self.zero_count,
            readback_envs=self.readback,mass_and_inertia=self.dynamics[0],finger_mu=list(self.args.coefficients[0][1:6]),
            fixed_pair_coupon_sha=hashlib.sha256((here/'run/fusion_friction31_coupon.json').read_bytes()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['seed','steps','n','iteration','final-iteration']:p.add_argument('--'+k,type=int,default=0)
    for k in ['domain','prefix','mode','out']:p.add_argument('--'+k,required=True)
    a=p.parse_args()
    a.radius_mm,a.mm,a.setter,a.variant=.5,4,'spawn','continued'
    a.arm='guard' if a.mode=='fit' else 'compare'
    assert all(json.loads((here/'run/fusion_friction31_coupon.json').read_text())['checks'].values())
    assert all(json.loads((here/'run/fusion_friction31_hand_probe.json').read_text())['checks'].values())
    run(a,experiment=PalmFriction(a))
