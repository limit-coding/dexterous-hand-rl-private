"""Redistribute the same-duration fused finger cycle around a held-out-confirmed backward-motion interval."""
import argparse
from common import np,torch
from rates import RateTrial
from surface_bus import run

CENTERS=(None,1/16,9/16)
LABELS=('original','target','opposite')
AMPLITUDE=.03

class Local(RateTrial):
    def __init__(self,args):
        super().__init__(args)
        self.groups=[(.5,rate) for rate in (1.,1.1) for _ in CENTERS]
        self.names=['rate%d_%s'%(rate,label) for rate in (100,110) for label in LABELS]
        self.materials=[(.1,.5,.8)]*len(self.groups)
        self.indices=[self.indices[0]]*len(self.groups)
        self.arms=[(3,'scan')]*len(self.groups)
        self.video_name=self.names[1]
        args.fixture_xyz_mm=[self.placements[i]['shift_mm'] for i in self.indices]
        args.coefficients=self.materials

    def controller(self,params,device,weights,layout,entry):
        ctrl=super().controller(params,device,weights,layout,entry)
        base=ctrl.reference
        centers=torch.zeros_like(ctrl.phase)
        amp=torch.zeros_like(centers)
        for ids,center in zip(layout,CENTERS*2):
            if center is not None:
                centers[ids]=center
                amp[ids]=AMPLITUDE
        self.displacement=torch.zeros_like(centers)
        self.drift=torch.zeros_like(centers)
        self.dclock=None
        def local(history):
            tick=ctrl.t+30
            if tick<600:
                return base(history)
            clock=ctrl.phase
            if self.dclock is None:
                self.dclock=clock.clone()
            self.drift=torch.maximum(self.drift,(clock-self.dclock).abs())
            blend=min(1.,(tick-600)/20.)
            shift=-amp*blend*torch.sin(2*np.pi*(clock.remainder(1.)-centers))
            applied=clock+shift
            self.displacement=torch.maximum(self.displacement,(applied-clock).abs())
            ctrl.phase=applied
            ref=base(history)
            # The motor waveform and PPO see the remapped phase. The underlying clock retains its original period.
            step=.02*ctrl.p[:,0]
            self.dclock+=step
            clock+=step
            ctrl.phase=clock
            return ref
        ctrl.reference=local
        return ctrl

    def summarize(self,result):
        super().summarize(result)
        for row,ids,c in zip(result['rows'],self.layout,CENTERS*2):
            shift=self.displacement[ids].max().item()
            assert (shift==0 if c is None else .002<shift<=AMPLITUDE+1e-5)
            row.update(phase_center=c,peak_phase_shift=shift)
        assert self.drift.max().item()<1.e-6
        result.update(phase_clock_drift=self.drift.max().item(),phase_amplitude=AMPLITUDE,
                      minimum_increment_ratio=1.-2*np.pi*AMPLITUDE,maximum_increment_ratio=1.+2*np.pi*AMPLITUDE)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('seed','steps','n'):
        p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.setter,a.mode,a.radius_mm='spawn','validate',.5
    run(a,experiment=Local(a))
