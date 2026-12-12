import argparse
import hashlib
from pathlib import Path
from common import here,np,torch
from anatomy import anatomical_groups,FINGERS
from rates import RateTrial
from sequential_pad_loop import PadLoop
from surface_bus import run

PAIRS=[(.5,.5),(.35,.65),(.65,.35),(.35,.35),(.65,.65)]
NAMES=['uniform','thumb_low_ring_high','thumb_high_ring_low','both_low','both_high']

class Uneven(RateTrial):
    def __init__(self,args):
        super().__init__(args)
        self.groups=[(.5,1.)]*len(PAIRS)
        self.names=NAMES
        self.video_name=NAMES[1]
        self.materials=[(.1,.5,.8)]*len(PAIRS)
        self.indices=[self.indices[0]]*len(PAIRS)
        self.arms=[(3,'scan')]*len(PAIRS)
        args.fixture_xyz_mm=[self.placements[self.indices[0]]['shift_mm']]*len(PAIRS)
        args.coefficients=[(.1,t,.5,.5,r,.5,.8) for t,r in PAIRS]

    def configure(self,sim,layout):
        PadLoop.configure(self,sim,layout)
        checks=[]
        for ids,coefficients in zip(layout,self.args.coefficients):
            for i in ids:
                env=sim.envs[i]
                hand=sim.gym.find_actor_handle(env,'gmh15')
                ranges=sim.gym.get_actor_rigid_body_shape_indices(env,hand)
                groups=anatomical_groups(sim.pad_body_names,ranges)
                props=sim.gym.get_actor_rigid_shape_properties(env,hand)
                vals=np.array([x.friction for x in props])
                expected=np.full(len(vals),.8)
                for group,value in zip(groups,coefficients):
                    expected[list(group)]=value
                np.testing.assert_allclose(expected,vals,rtol=0,atol=1.e-5)
                cube=sim.gym.find_actor_handle(env,'cube')
                assert all(abs(s.friction-.8)<1.e-5 for s in sim.gym.get_actor_rigid_shape_properties(env,cube))
            checks.append(len(ids))
        self.readback=checks
        self.shape_counts=[len(g) for g in groups]
        previous=sim.post_physics_step
        self.first_drop=torch.full((layout.size,),-1,dtype=torch.long,device=sim.motor_targets.device)
        tick=0
        def record():
            nonlocal tick
            previous()
            tick+=1
            self.first_drop[(self.first_drop<0)&sim.extras['drop'].bool()]=tick
        sim.post_physics_step=record

    def summarize(self,result):
        super().summarize(result)
        for row,values in zip(result['rows'],self.args.coefficients):
            del row['pad_mu']
            row['pad_mu_by_finger']=list(values[1:6])
        result.update(finger_order=FINGERS,readback_envs=self.readback,
                      separated_shapes=self.shape_counts,
                      runtime_sha256={f:hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest()
                                      for f in ('gmh15_task.py','surface_handoff.py')})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('seed','n','steps'):
        p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.radius_mm,a.mode,a.setter=.5,'validate','spawn'
    run(a,experiment=Uneven(a))
