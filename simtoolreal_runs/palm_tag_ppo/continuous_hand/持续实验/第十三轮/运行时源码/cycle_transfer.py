"""Follow the locked cycle adjustment for longer or with reduced cube-surface friction."""
import argparse
from common import np
from cycle_speed_training import CycleStudy


class Transfer(CycleStudy):
    def __init__(self,args):
        super().__init__(args)
        assert len(self.options)==2
        if args.test_friction:
            self.options=[s for s in self.options for _ in range(2)]
            self.scales=[1.,.5,1.,.5]
            self.names=[f'cycle_{i}_cube_{tag}' for i in range(2) for tag in ('original','half')]
            self.video_name=self.names[-1]
        else:
            self.scales=[1.,1.]

    def configure(self,sim,layout):
        super().configure(sim,layout)
        self.material=float(sim.cfg['env']['friction'])
        for scale,lanes in zip(self.scales,layout):
            if scale==1:
                continue
            for lane in lanes:
                env=sim.envs[lane]
                cube=sim.gym.find_actor_handle(env,'cube')
                shapes=sim.gym.get_actor_rigid_shape_properties(env,cube)
                for shape in shapes:
                    shape.friction=self.material*scale
                sim.gym.set_actor_rigid_shape_properties(env,cube,shapes)
        for scale,lanes in zip(self.scales,layout):
            for lane in lanes:
                env=sim.envs[lane]
                for name,coeff in [('cube',self.material*scale),('gmh15',self.material)]:
                    handle=sim.gym.find_actor_handle(env,name)
                    shapes=sim.gym.get_actor_rigid_shape_properties(env,handle)
                    assert len(shapes)>0 and all(abs(s.friction-coeff)<1.e-5 for s in shapes)

    def summarize(self,result):
        super().summarize(result)
        result['original_friction']=self.material
        for row,scale in zip(result['rows'],self.scales):
            row['cube_friction']=self.material*scale


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--test-friction',action='store_true')
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--radius-mm',type=float,required=True)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    args.previous='fusion_cyclespeed12_select'
    args.mode='validate'
    args.endurance=args.steps==9000
    run(args,experiment=Transfer(args))
