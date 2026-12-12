"""Isolate fixed-surface friction with finger interactions preserved within a single rigid cube."""
import argparse
import json
import hashlib
from pathlib import Path
from common import here,np,torch
from guard_fingers import Uneven
from anatomy import anatomical_groups
from sequential_pad_loop import PadLoop
from surface_bus import run

NAMES=['stock','dual_normal','normal_only','unsupported']
class SplitTrial(Uneven):
    def __init__(self,a):
        super().__init__(a)
        self.names=NAMES
        self.video_name='normal_only'
        self.groups=[(.5,1.)]*4
        self.indices=[self.indices[0]]*4
        self.materials=[(.1,.5,.8)]*4
        self.arms=[(3,'scan')]*4
        a.fixture_xyz_mm=[[-.6,6.6,5.1]]*4
        a.coefficients=[(.1,.65,.5,.5,.35,.5,.8)]*4
    def configure(self,sim,layout):
        PadLoop.configure(self,sim,layout)
        self.readback=[]
        self.diagonals=[]
        for mode,ids in enumerate(layout):
            inertia=[]
            for i in ids:
                env=sim.envs[i]
                hand=sim.gym.find_actor_handle(env,'gmh15')
                cube=sim.gym.find_actor_handle(env,'cube')
                groups=anatomical_groups(sim.pad_body_names,sim.gym.get_actor_rigid_body_shape_indices(env,hand))
                hp=sim.gym.get_actor_rigid_shape_properties(env,hand)
                cp=sim.gym.get_actor_rigid_shape_properties(env,cube)
                mass=sim.gym.get_actor_rigid_body_properties(env,cube)
                assert len(cp)==(2 if mode else 1) and len(mass)==1
                v=mass[0]
                inertia.append([v.mass,v.inertia.x.x,v.inertia.y.y,v.inertia.z.z,v.com.x,v.com.y,v.com.z])
                expected=np.full(len(hp),.8)
                for grp,mu in zip(groups,[0. if mode==2 else .1,.65,.5,.5,.35,.5,.8]):
                    expected[list(grp)]=mu
                np.testing.assert_allclose([h.friction for h in hp],expected,atol=1.e-5)
                for j,h in enumerate(hp):
                    fixed=j in groups[0]
                    active=[k for k,c in enumerate(cp) if not (h.filter&c.filter)]
                    assert active==([0] if not mode or not fixed else ([] if mode==3 else [1]))
                    if active:
                        assert abs(cp[active[0]].friction-(0. if mode==2 and fixed else .8))<1.e-5
            inertia=np.asarray(inertia)
            np.testing.assert_allclose(inertia,np.broadcast_to(inertia[0],inertia.shape),atol=1.e-8)
            self.diagonals.append(inertia[0].tolist())
            self.readback.append(len(ids))
        # Same mass, inertia tensor diagonal and COM for both 54 mm representations.
        np.testing.assert_allclose(self.diagonals,np.broadcast_to(self.diagonals[0],np.shape(self.diagonals)),rtol=2.e-4,atol=2.e-8)
        self.shape_counts=[len(g) for g in groups]
        self.first_drop=torch.full((layout.size,),-1,dtype=torch.long,device=sim.motor_targets.device)
        prev=sim.post_physics_step
        tick=0
        def record():
            nonlocal tick
            prev()
            tick+=1
            self.first_drop[(self.first_drop<0)&sim.extras['drop'].bool()]=tick
        sim.post_physics_step=record
    def summarize(self,r):
        super().summarize(r)
        for mode,row in enumerate(r['rows']):
            row['palm_mu']=0. if mode==2 else .1
            row['cube_mu_at_palm']=0. if mode==2 else (.8 if mode!=3 else None)
            row['cube_mu_at_fingers']=.8
            row['palm_support']=mode!=3
        r.update(mass_inertia_com=self.diagonals,cube_shapes=[1,2,2,2],
                 verified_coupon_sha256=hashlib.sha256((here/'run/fusion_friction31_coupon.json').read_bytes()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['seed','n','steps']:p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.mode,a.setter,a.radius_mm='validate','spawn',.5
    assert all(json.loads((here/'run/fusion_friction31_coupon.json').read_text())['checks'].values())
    run(a,experiment=SplitTrial(a))
