"""Test a modest phase-rate change once the fused policy has run for twelve seconds."""
import argparse
import hashlib
from common import here, np, torch
from finger_trial import FingerTrial
from pad_ppo_transfer import PadResidual
from residual_ppo import Policy
from surface_bus import run

RATES=(1.,.9,1.1)


class RateTrial(FingerTrial):
    def __init__(self,args):
        super().__init__(args)
        self.groups=[(mu,rate) for mu in (.8,.5,.3) for rate in RATES]
        self.materials=[(.1,mu,.8) for mu,_ in self.groups]
        self.names=['pad%d_rate%d'%(round(10*mu),round(100*rate)) for mu,rate in self.groups]
        self.video_name='pad5_rate110'
        self.indices=[self.indices[0]]*len(self.groups)
        self.arms=[(3,'scan')]*len(self.groups)
        args.fixture_xyz_mm=[self.placements[i]['shift_mm'] for i in self.indices]
        args.coefficients=self.materials

    def controller(self,params,device,weights,layout,entry):
        path=here/'run/fusion_spawnppo18_iter12.pt'
        self.digest=hashlib.sha256(path.read_bytes()).hexdigest()
        ck=torch.load(path,map_location=device)
        self.iteration=ck['iteration']
        assert self.iteration==12
        model=Policy().to(device).eval()
        model.load_state_dict(ck['model'])
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        self.control=PadResidual(params,device,weights,{1:model},layout,[(1,'scan')]*len(layout),None,
                                 np.tile(self.warp,(len(params),1)))
        original=self.control.reference
        baseline=self.control.p[:,0].clone()
        assert torch.all(baseline>0) and torch.max(baseline)-torch.min(baseline)<1.e-6
        ratios=np.ones(layout.size)
        for ids,(_,rate) in zip(layout,self.groups):
            ratios[ids]=rate
        ratios=torch.as_tensor(ratios,dtype=baseline.dtype,device=device)
        self.hz=baseline[0].item()
        self.phase_error=torch.zeros((),device=device)
        self.full_steps=0

        def change(history):
            tick=self.control.t+30
            blend=min(1.,max(0.,(tick-600)/20.))
            if tick>600:
                self.control.p[:,0].copy_(baseline*(1+blend*(ratios-1)))
            before=self.control.phase.clone() if tick>=600 else None
            output=original(history)
            if before is not None:
                actual=self.control.phase-before
                self.phase_error=torch.maximum(self.phase_error,(actual-.02*baseline*(1+blend*(ratios-1))).abs().max())
                self.full_steps+=int(blend==1.)
            return output
        self.control.reference=change
        return self.control

    def summarize(self,result):
        super().summarize(result)
        assert self.full_steps==self.args.steps-620 and self.phase_error.item()<1.e-5
        result.update(first_ramp_tick=600,full_rate_tick=620,base_hz=self.hz,
                      full_steps=self.full_steps,max_phase_step_error=self.phase_error.item())
        for row,(_,rate) in zip(result['rows'],self.groups):
            row['rate_factor']=rate


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('seed','steps','n'):
        p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.setter='spawn'
    a.mode='validate'
    a.radius_mm=.5
    assert a.steps in (650,3000)
    run(a,experiment=RateTrial(a))
