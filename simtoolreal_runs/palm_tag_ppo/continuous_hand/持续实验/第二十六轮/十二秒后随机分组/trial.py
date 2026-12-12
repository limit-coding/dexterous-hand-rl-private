"""Randomize the remaining controller at a 12-second landmark after recording the common prefix."""
import argparse
from common import np,torch
from rates import RateTrial
from pad_ppo_transfer import PadResidual
from finger_trial import FingerTrial
from surface_bus import run

NAMES=['original','fast','local']
def allocate(seed,strata,net,tail):
    rng=np.random.default_rng(np.random.SeedSequence([seed,4287]))
    arm=np.full(len(strata),-1)
    block=np.full(len(strata),-1)
    counter=0
    for key in np.unique(strata):
        candidates=np.flatnonzero(strata==key)
        # Adjacent lanes within stratum have similar accumulated progress. Randomize ties and treatment.
        covariate=net[candidates]/360+tail[candidates]/120
        ordered=candidates[np.lexsort((rng.random(len(candidates)),covariate))]
        for start in range(0,len(ordered),3):
            batch=ordered[start:start+3]
            arm[batch]=rng.permutation(3)[:len(batch)]
            if len(batch)==3:
                block[batch]=counter
                counter+=1
    assert np.all(arm>=0)
    return arm,block


class Landmark(RateTrial):
    def __init__(self,args):
        super().__init__(args)
        self.groups=[(.5,1.)]
        self.materials=[(.1,.5,.8)]
        self.indices=[self.indices[0]]
        self.arms=[(3,'scan')]
        self.names=['randomized_hand']
        self.video_name=self.names[0]
        args.fixture_xyz_mm=[self.placements[self.indices[0]]['shift_mm']]
        args.coefficients=self.materials

    def configure(self,sim,layout):
        super().configure(sim,layout)
        dev=sim.motor_targets.device
        self.angles=torch.zeros((600,layout.size),device=dev)
        self.ended=torch.zeros(layout.size,dtype=torch.bool,device=dev)
        parent=sim.post_physics_step
        tick=0
        def record():
            nonlocal tick
            parent()
            if tick<600:
                self.angles[tick]=sim.extras['rotation_toward_goal'].nan_to_num()
                self.ended|=sim.reset_buf.bool()|sim.extras['drop'].bool()|sim.extras['invalid'].bool()
            tick+=1
        sim.post_physics_step=record

    def controller(self,params,device,weights,layout,entry):
        ctrl=super().controller(params,device,weights,layout,entry)
        ids=layout[0]
        hz=ctrl.p[:,0].clone()
        self.groups_by_lane=None
        self.max_clock_error=torch.zeros((),device=device)
        self.max_shift=torch.zeros_like(hz)
        def apply(history):
            tick=ctrl.t+30
            if tick<600:
                return PadResidual.reference(ctrl,history)
            if tick==600:
                delta=np.rad2deg(self.angles[:,ids].cpu().numpy().astype(float))
                cum=np.vstack((np.zeros((1,len(ids))),delta.cumsum(0)))
                window=cum[100:]-cum[:-100]
                ended=self.ended[ids].cpu().numpy()
                worst=window.min(0)
                category=np.where(ended,0,np.where(worst>=15.,2,1))
                a,b=allocate(self.args.seed,category,cum[-1],window[-1])
                self.groups_by_lane=torch.empty_like(hz,dtype=torch.long)
                self.groups_by_lane[ids]=torch.as_tensor(a,device=device)
                self.design=dict(arm=a.tolist(),block=b.tolist(),stratum=category.tolist(),
                    pre_net_deg=cum[-1].tolist(),pre_last2_deg=window[-1].tolist(),
                    pre_min2_deg=worst.tolist(),pre_ended=ended.tolist())
            blend=min(1.,(tick-600)/20.)
            arm=self.groups_by_lane
            hz_this=hz*(1+blend*.10*(arm==1))
            ctrl.p[:,0].copy_(hz_this)
            clock=ctrl.phase
            shift=-.03*blend*(arm==2)*torch.sin(2*np.pi*(clock.remainder(1.)-1/16))
            applied=clock+shift
            self.max_shift=torch.maximum(self.max_shift,(applied-clock).abs())
            ctrl.phase=applied.clone()
            ref=PadResidual.reference(ctrl,history)
            step=.02*hz_this
            self.max_clock_error=torch.maximum(self.max_clock_error,(ctrl.phase-applied-step).abs().max())
            clock+=step
            ctrl.phase=clock
            return ref
        ctrl.reference=apply
        return ctrl

    def summarize(self,result):
        FingerTrial.summarize(self,result)
        # The reused surface assembly reports one common physical material. Treatment is assigned per lane at 12 s.
        peaks=self.max_shift[self.layout[0]].cpu().numpy()
        a=np.array(self.design['arm'])
        assert np.all(peaks[a!=2]==0) and peaks[a==2].min()>.002
        assert self.max_clock_error.item()<1.e-5
        result.update(landmark_tick=600,labels=NAMES,allocation=self.design,base_hz=self.hz,
                      max_shift_by_arm=[float(peaks[a==i].max()) for i in range(3)],
                      max_clock_step_error=self.max_clock_error.item())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('seed','steps','n'):
        p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.setter,a.mode,a.radius_mm='spawn','validate',.5
    run(a,experiment=Landmark(a))
