"""Record fused hand observations and independently labelled early cube motion."""
import argparse
from common import here,np,torch
from pad_feedback_trial import PadStudy


class Observer(PadStudy):
    def __init__(self,args):
        super().__init__(args)
        assert self.split
        self.arms=[(1,'pad_quantized')]
        self.names=['cycle_1_pad_quantized']
        self.video_name=self.names[0]
        self.frames=[]
        self.xyz=[]
        self.alive=[]
        self.ticks=[]

    def observe_actor(self,tick,obs):
        if tick%5==0 and tick<=200:
            self.ticks.append(tick)
            ids=self.layout[0]
            self.frames.append(obs[ids,-1].cpu().numpy().copy())
            self.xyz.append(self.sim.root_states[ids,1,:3].cpu().numpy().copy())
            self.alive.append(self.seen[ids].cpu().numpy().copy())

    def summarize(self,result):
        super().summarize(result)
        assert self.ticks==list(range(0,201,5))
        assert np.isfinite(self.frames).all() and np.isfinite(self.xyz).all()
        assert np.all(np.diff(np.asarray(self.alive,dtype=int),axis=0)<=0)
        np.savez_compressed(here/'run'/(self.args.out+'_hand.npz'),ticks=self.ticks,
                            obs=self.frames,xyz=self.xyz,alive=self.alive,seed=result['seed'])
        result['recorded_hand_lane_order']='same order as result rows'


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,default=384)
    p.add_argument('--steps',type=int,default=210)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    run(a,experiment=Observer(a))
