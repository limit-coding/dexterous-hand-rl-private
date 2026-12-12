"""Matched PPO training at two clearance penalty distances in the thumb-high material."""
import argparse
import copy
from common import np
from width_guard import GuardPPO
from late_training import LatePPO, WARM
from anatomy import anatomical_groups
from surface_bus import run

class Margin(GuardPPO):
    def __init__(self,args):
        template=copy.copy(args)
        template.mode='fit'
        template.iteration=1
        LatePPO.__init__(self,template)
        self.args=args
        self.fit=args.mode=='fit'
        self.margin=args.mm*.001
        if self.fit:
            self.candidates=[args.iteration]
            self.names=['width%d'%args.mm]
        else:
            self.candidates=[0,1,2]
            self.models_to_test=[WARM]+[self.root/(args.prefix+'_w%d_iter%02d.pt'%(mm,args.final_iteration)) for mm in [4,10]]
            self.names=['reference','width4','width10']
        self.video_name=self.names[-1]
        self.arms=[(i,'scan') for i in range(len(self.candidates))]
        self.settings=[(1,.25,1.5)]*len(self.arms)
        args.fixture_xyz_mm=[self.shift]*len(self.arms)
        args.coefficients=[(.1,.65,.5,.5,.35,.5,.8)]*len(self.arms)

    def configure(self,sim,layout):
        super().configure(sim,layout)
        for ids,coeff in zip(layout,self.args.coefficients):
            for i in ids:
                env=sim.envs[i]
                hand=sim.gym.find_actor_handle(env,'gmh15')
                groups=anatomical_groups(sim.pad_body_names,sim.gym.get_actor_rigid_body_shape_indices(env,hand))
                props=sim.gym.get_actor_rigid_shape_properties(env,hand)
                expected=np.full(len(props),.8)
                for group,value in zip(groups,coeff):
                    expected[list(group)]=value
                np.testing.assert_allclose([p.friction for p in props],expected,rtol=0,atol=1.e-5)
                cube=sim.gym.find_actor_handle(env,'cube')
                assert all(abs(p.friction-.8)<1.e-5 for p in sim.gym.get_actor_rigid_shape_properties(env,cube))
        self.readback=[len(ids) for ids in layout]

    def summarize(self,result):
        super().summarize(result)
        result.update(readback_envs=self.readback,finger_mu=list(self.args.coefficients[0][1:6]),
                      palm_mu=.1,shell_mu=.8,cube_mu=.8)
        if not self.fit:
            result['training_margins_mm']=[None,4,10]
            assert result['guard_cost_max']==0

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['seed','n','steps','mm','iteration','final-iteration']:
        p.add_argument('--'+k,type=int,default=0)
    for k in ['prefix','out','mode']:
        p.add_argument('--'+k,required=True)
    a=p.parse_args()
    a.radius_mm,a.setter,a.variant=.5,'spawn','continued'
    a.arm='guard' if a.mode=='fit' else 'compare'
    assert (a.mode=='fit' and a.mm in (4,10) and a.iteration>0) or (a.mode=='validate' and a.final_iteration>0)
    run(a,experiment=Margin(a))
