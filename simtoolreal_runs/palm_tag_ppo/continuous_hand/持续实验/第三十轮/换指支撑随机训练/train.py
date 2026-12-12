"""Compare normal and mixed support training with an identical clearance cost and warm start."""
import argparse
import os
import hashlib
from pathlib import Path
from common import np
from width import Margin
from width_guard import GuardPPO
from late_training import WARM
from anatomy import anatomical_groups
from surface_bus import run

class Mixed(Margin):
    def __init__(self,a):
        super().__init__(a)
        if self.fit:
            self.names=[a.domain]
        else:
            self.names=['reference','normal','mixed']
            self.models_to_test=[WARM]+[self.root/(a.prefix+'_'+d+'_iter%02d.pt'%a.final_iteration) for d in self.names[1:]]
        self.video_name=self.names[-1]
    def configure(self,sim,layout):
        super().configure(sim,layout)
        mask=np.load(os.environ['GMH15_SUPPORT_MASK'])
        self.counts=[]
        for group in layout:
            actual=[]
            for i in group:
                env=sim.envs[i]
                h=sim.gym.find_actor_handle(env,'gmh15')
                c=sim.gym.find_actor_handle(env,'cube')
                cp=sim.gym.get_actor_rigid_shape_properties(env,c)
                hp=sim.gym.get_actor_rigid_shape_properties(env,h)
                parts=anatomical_groups(sim.pad_body_names,sim.gym.get_actor_rigid_body_shape_indices(env,h))[0]
                assert len(cp)==1 and cp[0].filter==(1<<20)+(1<<21)
                blocked={k for k,p in enumerate(hp) if cp[0].filter&p.filter}
                assert blocked==(parts if mask[i] else set())
                actual.append(bool(blocked))
            self.counts.append(sum(actual))
        expected=dict(normal=0,mixed=self.args.n//2,off=self.args.n)[self.args.domain]
        assert self.counts==[expected]*len(layout)
    def summarize(self,r):
        GuardPPO.summarize(self,r)
        r.update(domain=self.args.domain,suppressed_by_arm=self.counts,material_readbacks=self.readback,
            finger_mu=list(self.args.coefficients[0][1:6]),warm_sha256=hashlib.sha256(WARM.read_bytes()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['seed','steps','n','iteration','final-iteration']:
        p.add_argument('--'+k,type=int,default=0)
    for k in ['domain','mode','prefix','out']:
        p.add_argument('--'+k,required=True)
    a=p.parse_args()
    a.mm,a.radius_mm,a.setter,a.variant=4,.5,'spawn','continued'
    a.arm='guard' if a.mode=='fit' else 'compare'
    assert (a.mode=='fit' and a.domain in ['normal','mixed']) or (a.mode=='validate' and a.domain in ['normal','off'])
    run(a,experiment=Mixed(a))
