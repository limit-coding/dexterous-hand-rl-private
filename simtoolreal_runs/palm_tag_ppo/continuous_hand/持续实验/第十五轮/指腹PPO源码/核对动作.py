"""Compare the transfer implementation to the trained actuator head and unwarped reference."""
import json
from common import here,np,torch
from residual_ppo import Policy
from shared_loop_ppo import ResidualControl
from pad_ppo_transfer import PadResidual
from pad_support_training import SupportStroke
from cycle_speed_training import WarpedStroke

n=12
dev='cpu'
torch.set_num_threads(1)
torch.manual_seed(92173)
w0=json.loads((here/'run/entry_library8.json').read_text())['weights'][1]
p0=json.loads((here/'run/rhythm_a7.json').read_text())[0]['params']
weights=np.tile(w0,(n,1))
params=np.tile(p0,(n,1))
layout=np.asarray([np.arange(0,n,2),np.arange(1,n,2)])
groups=[(0,0),(1,0)]
model=Policy().eval()
model.load_state_dict(torch.load(here/'run/fusion_residualppo13_iter20.pt',map_location=dev)['model'])
left=ResidualControl(params.copy(),dev,weights,{1:model},layout,groups,None)
right=PadResidual(params.copy(),dev,weights,{1:model},layout,groups,None,np.zeros((n,2)))
warp=np.tile([.025,.08],(n,1))
base=WarpedStroke(params.copy(),dev,weights,warp)
settings=np.tile([.028,.9,1],(n,1))
settings[::2]=[0.,1.,0]
new=SupportStroke(params.copy(),dev,weights,warp,settings,np.zeros((105,n)))
maxdiff=0.
with torch.no_grad():
    for t in range(350):
        h=torch.rand((n,4,26))
        h[:,:,:14]=h[:,:,:14]*2-1
        r1=left.reference(h)
        r2=right.reference(h)
        torch.testing.assert_close(r1,r2,rtol=0,atol=1.e-6)
        maxdiff=max(maxdiff,float((r1-r2).abs().max()))
        v0=base.reference(h)
        v1=new.reference(h)
        torch.testing.assert_close(v0[::2],v1[::2],rtol=0,atol=0)
        torch.testing.assert_close(v0[:,[0,1,2,4,5,6]],v1[:,[0,1,2,4,5,6]],rtol=0,atol=0)
        if t>=105:
            torch.testing.assert_close(v0,v1,rtol=0,atol=0)
    assert 0<float(new.used.max())<=.028001
    print(dict(frames=350,lanes=n,ppo_max_difference=maxdiff,support_peak=float(new.used.max())))
