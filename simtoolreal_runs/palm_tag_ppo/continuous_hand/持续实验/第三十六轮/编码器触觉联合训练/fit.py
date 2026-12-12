"""PPO test of explicit per-motor encoder/contact interactions throughout the first ten seconds."""
import argparse
import hashlib
import json
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import late_training
from common import np,torch
from residual_ppo import Policy as BasePolicy
from late_training import WARM
from surface_bus import run
from channels import contact_channels

folder=Path(__file__).resolve().parent
spec=spec_from_file_location('friction_policy_base',folder.parent/'fricppo31_src/train.py')
palm=module_from_spec(spec)
spec.loader.exec_module(palm)
cal=json.loads((folder/'calibration.json').read_text())['branches']

class ContactLayer(torch.nn.Linear):
    def __init__(self,old):
        super().__init__(old.in_features,old.out_features)
        self.weight=old.weight
        self.bias=old.bias
        self.extra=torch.nn.Parameter(torch.zeros(old.out_features,14))
        self.register_buffer('mode_id',torch.tensor(0,dtype=torch.long))
        self.register_buffer('norm_mean',torch.zeros(14))
        self.register_buffer('norm_sd',torch.ones(14))
        self.select_mode('plain')

    def select_mode(self,name):
        self.coupled=name=='coupled'
        self.mode_id.fill_(int(self.coupled))
        self.norm_mean.copy_(torch.as_tensor(cal[name]['mean']))
        self.norm_sd.copy_(torch.as_tensor(cal[name]['sd']))

    def forward(self,x):
        channels=contact_channels(x,self.coupled)
        z=((channels-self.norm_mean)/self.norm_sd).clamp(-6,6)
        return super().forward(x)+torch.nn.functional.linear(z,self.extra)

class FusionPolicy(BasePolicy):
    init_mode='plain'
    def __init__(self):
        super().__init__()
        self.actor[0]=ContactLayer(self.actor[0])

    def load_state_dict(self,params,strict=True):
        layer=self.actor[0]
        if 'actor.0.extra' not in params:
            result=super().load_state_dict(params,strict=False)
            assert set(result.missing_keys)=={'actor.0.'+k for k in ('extra','mode_id','norm_mean','norm_sd')} and not result.unexpected_keys
            layer.select_mode(self.init_mode)
            assert not torch.any(layer.extra)
        else:
            result=super().load_state_dict(params,strict=True)
            layer.coupled=bool(layer.mode_id.item())
            name='coupled' if layer.coupled else 'plain'
            np.testing.assert_allclose(layer.norm_mean.cpu().numpy(),cal[name]['mean'],atol=1.e-6)
            np.testing.assert_allclose(layer.norm_sd.cpu().numpy(),cal[name]['sd'],atol=1.e-6)
        return result

def blend(decision):
    return max(0.,min(1.,(decision+1)/5.,(94-decision)/5.))

class JointFusion(palm.PalmFriction):
    def __init__(self,a):
        super().__init__(a)
        self.names=[a.branch] if self.fit else ['reference','plain','coupled']
        self.video_name=self.names[-1]
        if not self.fit:
            self.models_to_test=[WARM]+[self.root/(a.prefix+'_'+b+'_iter%02d.pt'%a.final_iteration) for b in self.names[1:]]

    def summarize(self,r):
        super().summarize(r)
        if self.fit:
            layer=self.trainer.model.actor[0]
            assert layer.coupled==(self.args.branch=='coupled')
            size=float(layer.extra.square().sum().sqrt())
            assert size>0 and r['training']['decision_steps']==94
            r['learned_extra_norm']=size
        r.update(first_modifiable_tick=30,full_weight_tick=50,fade_last_ticks=[480,500],
                 branch=self.args.branch,motor_to_pad=[1,2,3,4,0,0,0],
                 calibration_sha=hashlib.sha256((folder/'calibration.json').read_bytes()).hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('n','seed','steps','iteration','final-iteration'):p.add_argument('--'+k,type=int,default=0)
    for k in ('mode','domain','branch','prefix','out'):p.add_argument('--'+k,required=True)
    a=p.parse_args()
    a.radius_mm,a.setter,a.variant,a.mm=.5,'spawn','continued',4
    a.arm='guard' if a.mode=='fit' else 'compare'
    assert a.mode=='validate' or a.mode=='fit' and a.steps==500 and a.branch in ('plain','coupled')
    FusionPolicy.init_mode='coupled' if a.branch=='coupled' else 'plain'
    late_training.Policy=FusionPolicy
    late_training.LOCKED=0
    late_training.mix_weight=blend
    run(a,experiment=JointFusion(a))
