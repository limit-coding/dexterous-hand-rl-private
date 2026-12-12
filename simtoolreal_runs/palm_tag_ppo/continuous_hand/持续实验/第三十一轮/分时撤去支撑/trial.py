"""Identical fused stroke with staggered withdrawal of two fixed-surface contacts."""
import argparse
import hashlib
import json
from pathlib import Path
from common import here,np
from guard_fingers import Uneven
from collision_pair import BITS
from filters31 import set_cube
from anatomy import anatomical_groups
from surface_bus import run

NAMES=['untouched','sham','off_start','off_after_hold','off_after_first','off_after_handoff']
ONSET=[None,None,0,30,210,500]
class Window(Uneven):
    def __init__(self,a):
        super().__init__(a)
        self.names=NAMES
        self.video_name=NAMES[4]
        self.groups=[(.5,1.)]*6
        self.indices=[self.indices[0]]*6
        self.materials=[(.1,.5,.8)]*6
        self.arms=[(3,'scan')]*6
        a.fixture_xyz_mm=[[-.6,6.6,5.1]]*6
        a.coefficients=[(.1,.65,.5,.5,.35,.5,.8)]*6
    def configure(self,sim,layout):
        super().configure(sim,layout)
        self.audit=[]
        def update(tick):
            counts=[]
            for a,ids in enumerate(layout):
                disabled=ONSET[a] is not None and tick>=ONSET[a]
                hits=0
                for i in ids:
                    env=sim.envs[i]
                    cube=sim.gym.find_actor_handle(env,'cube')
                    if a and tick:
                        set_cube(sim.gym,env,cube,disabled)
                    props=sim.gym.get_actor_rigid_shape_properties(env,cube)
                    mask=props[0].filter
                    assert mask==(sum(BITS) if disabled else 0)
                    if tick==0:
                        hand=sim.gym.find_actor_handle(env,'gmh15')
                        parts=anatomical_groups(sim.pad_body_names,sim.gym.get_actor_rigid_body_shape_indices(env,hand))[0]
                        hp=sim.gym.get_actor_rigid_shape_properties(env,hand)
                        assert {j for j,p in enumerate(hp) if p.filter&sum(BITS)}==parts
                    hits+=bool(mask)
                counts.append(hits)
            self.audit.append(dict(after_tick=tick,disabled_counts=counts))
        update(0)
        prev=sim.post_physics_step
        tick=0
        def post():
            nonlocal tick
            prev()
            tick+=1
            if tick in (30,210,500):
                update(tick)
        sim.post_physics_step=post
    def summarize(self,r):
        super().summarize(r)
        assert len(self.audit)==4
        r.update(removal_tick=ONSET,filter_audit=self.audit,predictive_inputs='original fused hand policy',
            runtime_scene_sha256=hashlib.sha256(Path(__file__).with_name('gmh15_task.py').read_bytes()).hexdigest(),
            filter_probe=json.loads((here/'run/fusion_window31_load_check.json').read_text())['checks'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['n','seed','steps']:p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.mode,a.setter,a.radius_mm='validate','spawn',.5
    assert all(json.loads((here/'run/fusion_window31_load_check.json').read_text())['checks'].values())
    run(a,experiment=Window(a))
