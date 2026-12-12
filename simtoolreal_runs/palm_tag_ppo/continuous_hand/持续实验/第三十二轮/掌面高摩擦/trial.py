"""Hold geometry, finger materials and normal contact fixed across all four palm material pairs."""
import argparse
import json
import hashlib
from common import np,torch,here
from anatomy import anatomical_groups
from guard_fingers import Uneven
from sequential_pad_loop import PadLoop
from surface_bus import run
from materials import NAMES,PAIRS

class MaterialTest(Uneven):
    def __init__(self,a):
        super().__init__(a)
        self.names=NAMES
        self.video_name='both120'
        self.groups=[(.5,1.)]*4
        self.indices=[self.indices[0]]*4
        self.materials=[(.1,.5,.8)]*4
        self.arms=[(3,'scan')]*4
        a.fixture_xyz_mm=[[-.6,6.6,5.1]]*4
        a.coefficients=[(.1,.65,.5,.5,.35,.5,.8)]*4
    def configure(self,sim,layout):
        PadLoop.configure(self,sim,layout)
        self.readback=[]
        inertia=[]
        for (mu,cm),ids in zip(PAIRS,layout):
            for lane in ids:
                env=sim.envs[lane]
                gym=sim.gym
                h,c=[gym.find_actor_handle(env,n) for n in ('gmh15','cube')]
                groups=anatomical_groups(sim.pad_body_names,gym.get_actor_rigid_body_shape_indices(env,h))
                hp=gym.get_actor_rigid_shape_properties(env,h)
                cp=gym.get_actor_rigid_shape_properties(env,c)
                assert len(cp)==2
                np.testing.assert_allclose([v.friction for v in cp],[.8,cm],atol=1.e-6)
                expected=np.full(len(hp),.8)
                for subset,value in zip(groups,[mu,.65,.5,.5,.35,.5,.8]):
                    expected[list(subset)]=value
                np.testing.assert_allclose([v.friction for v in hp],expected,atol=1.e-6)
                for j,v in enumerate(hp):
                    assert [k for k,p in enumerate(cp) if not v.filter&p.filter]==[int(j in groups[0])]
                props=gym.get_actor_rigid_body_properties(env,c)
                assert len(props)==1
                b=props[0]
                inertia.append([b.mass,b.inertia.x.x,b.inertia.y.y,b.inertia.z.z,b.com.x,b.com.y,b.com.z])
            self.readback.append(len(ids))
        np.testing.assert_allclose(inertia,np.broadcast_to(inertia[0],np.shape(inertia)),atol=1e-8)
        self.inertia=inertia[0]
        self.shape_counts=[len(g) for g in groups]
        self.first_drop=torch.full((layout.size,),-1,dtype=torch.long,device=sim.motor_targets.device)
        original=sim.post_physics_step
        tick=0
        def record():
            nonlocal tick
            original()
            tick+=1
            self.first_drop[(self.first_drop<0)&sim.extras['drop'].bool()]=tick
        sim.post_physics_step=record
    def summarize(self,r):
        super().summarize(r)
        for row,pair in zip(r['rows'],PAIRS):
            row.update(palm_mu=pair[0],cube_mu_at_palm=pair[1],cube_mu_at_fingers=.8,palm_support=True)
        r.update(mass_inertia_com=self.inertia,coupon_hash=hashlib.sha256((here/'run/fusion_highmu32_coupon.json').read_bytes()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('n','steps','seed'):p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.mode,a.setter,a.radius_mm='validate','spawn',.5
    assert all(json.loads((here/'run/fusion_highmu32_coupon.json').read_text())['checks'].values())
    run(a,experiment=MaterialTest(a))
