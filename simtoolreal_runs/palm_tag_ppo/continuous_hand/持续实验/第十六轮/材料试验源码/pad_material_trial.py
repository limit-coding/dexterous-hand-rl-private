"""Stress-test independently modeled fingertip friction and palm/camera collision support."""
import argparse
import itertools
from common import np
from sequential_pad_loop import PadLoop

EXCLUDE=1<<20
FINGERS=('thumb','index','middle','ring','pinky')


class Materials(PadLoop):
    def __init__(self,args):
        super().__init__(args)
        self.groups=list(itertools.product((.8,.4),(False,True)))
        self.settings=[(1,.25,1.5)]*len(self.groups)
        self.arms=[(i,'scan') for i in range(len(self.groups))]
        self.names=[f'pad_{int(10*mu)}_palm_{"off" if off else "on"}' for mu,off in self.groups]
        self.video_name=self.names[-1]

    def configure(self,sim,layout):
        super().configure(sim,layout)
        assert abs(float(sim.cfg['env']['friction'])-.8)<1.e-6
        def parts(env):
            hand=sim.gym.find_actor_handle(env,'gmh15')
            cube=sim.gym.find_actor_handle(env,'cube')
            ranges=sim.gym.get_actor_rigid_body_shape_indices(env,hand)
            def indices(names):
                result=set()
                for name in names:
                    ix=sim.gym.find_actor_rigid_body_handle(env,hand,name)
                    assert ix>=0 and sim.pad_body_names[ix]==name
                    entry=ranges[ix]
                    assert entry.count>=1
                    result.update(range(entry.start,entry.start+entry.count))
                return result
            return hand,cube,indices(['right_palm_link','right_index_camera_link_0']),indices([f'right_{f}_tactile_link_0' for f in FINGERS])
        ref=None
        for (mu,off),lanes in zip(self.groups,layout):
            for lane in lanes:
                env=sim.envs[lane]
                hand,cube,palm,pads=parts(env)
                assert not palm.intersection(pads)
                props=sim.gym.get_actor_rigid_shape_properties(env,hand)
                box=sim.gym.get_actor_rigid_shape_properties(env,cube)
                filters=tuple(int(s.filter) for s in props)
                if ref is None:
                    ref=filters
                assert filters==ref and all(s.filter&EXCLUDE==0 and abs(s.friction-.8)<1e-5 for s in [*props,*box])
                if mu!=.8 or off:
                    for idx in pads:
                        props[idx].friction=mu
                    if off:
                        for idx in palm:
                            props[idx].filter|=EXCLUDE
                        for s in box:
                            s.filter|=EXCLUDE
                        sim.gym.set_actor_rigid_shape_properties(env,cube,box)
                    sim.gym.set_actor_rigid_shape_properties(env,hand,props)
        for (mu,off),lanes in zip(self.groups,layout):
            for lane in lanes:
                env=sim.envs[lane]
                hand,cube,palm,pads=parts(env)
                props=sim.gym.get_actor_rigid_shape_properties(env,hand)
                for idx,s in enumerate(props):
                    assert abs(s.friction-(mu if idx in pads else .8))<1.e-5
                    assert s.filter==(ref[idx]|(EXCLUDE if off and idx in palm else 0))
                for s in sim.gym.get_actor_rigid_shape_properties(env,cube):
                    assert abs(s.friction-.8)<1.e-5 and bool(s.filter&EXCLUDE)==off
        self.palm_shapes=len(palm)
        self.pad_shapes=len(pads)
        print('independently verified pad and palm/camera shapes',self.pad_shapes,self.palm_shapes,flush=True)

    def summarize(self,result):
        super().summarize(result)
        for (mu,off),row in zip(self.groups,result['rows']):
            row.update(pad_shape_friction=mu,cube_shape_friction=.8,palm_cube_collision=not off)
        result.update(pad_shapes=self.pad_shapes,palm_and_camera_shapes=self.palm_shapes)


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    run(args,experiment=Materials(args))
