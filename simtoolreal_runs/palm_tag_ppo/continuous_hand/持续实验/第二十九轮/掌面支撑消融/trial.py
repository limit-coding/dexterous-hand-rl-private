"""Frozen fused actor with and without physical support from the palm and camera shell."""
import argparse
from common import np
from anatomy import anatomical_groups
from collision_pair import BITS
from guard_fingers import Uneven
from surface_bus import run

class SupportTrial(Uneven):
    def __init__(self,a):
        super().__init__(a)
        self.names=['ordinary','no_palm_support']
        self.video_name=self.names[1]
        self.groups=[(.5,1.)]*2
        self.indices=[self.indices[0]]*2
        self.arms=[self.arms[0]]*2
        self.materials=[(.1,.5,.8)]*2
        a.fixture_xyz_mm=[[-.6,6.6,5.1]]*2
        a.coefficients=[(.1,.65,.5,.5,.35,.5,.8)]*2
    def configure(self,sim,layout):
        super().configure(sim,layout)
        for arm,ids in enumerate(layout):
            for i in ids:
                env=sim.envs[i]
                hand=sim.gym.find_actor_handle(env,'gmh15')
                cube=sim.gym.find_actor_handle(env,'cube')
                parts=anatomical_groups(sim.pad_body_names,sim.gym.get_actor_rigid_body_shape_indices(env,hand))[0]
                hp=sim.gym.get_actor_rigid_shape_properties(env,hand)
                cp=sim.gym.get_actor_rigid_shape_properties(env,cube)
                assert len(cp)==1 and cp[0].filter==sum(BITS)
                blocked={k for k,p in enumerate(hp) if cp[0].filter&p.filter}
                assert blocked==(parts if arm else set())
    def summarize(self,r):
        super().summarize(r)
        r.update(support_disabled=[False,True],filter_bits=list(BITS),filter_readbacks=list(self.readback),
                 excluded_parts=['right_palm_link','right_index_camera_link_0'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['n','steps','seed']:
        p.add_argument('--'+key,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.mode,a.setter,a.radius_mm='validate','spawn',.5
    run(a,experiment=SupportTrial(a))
