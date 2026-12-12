"""Cross the locked within-cycle timing with the locked slower rhythm at two 10 Hz timings."""
import argparse
import itertools
import json
from common import here,np
from cycle_speed_training import WarpedStroke
from heldout_sdk_loop import HeldoutSDK
from shared_sensor_loop import SharedLoop


class Transfer(HeldoutSDK):
    def __init__(self,args):
        self.args=args
        base=here/'run'
        speed=json.loads((base/'fusion_cyclespeed12_select.json').read_text())
        slow=json.loads((base/'fusion_sharedloop12_select.json').read_text())
        assert args.seed not in (speed['seed'],slow['seed'])
        self.warp=max(speed['rows'][1:],key=lambda r:r['utility'])['setting']
        self.slow=max(slow['candidates'][1:],key=lambda r:r['ranking_score'])['setting']
        self.arms=list(itertools.product(range(4),(0,2)))
        self.names=[f'rhythm_{i//2}_warp_{i%2}_touch_{lag*20}ms' for i,lag in self.arms]
        self.video_name=self.names[-1]

    def bus_schedule(self,phase,steps):
        if self.args.clock=='sdk':
            return HeldoutSDK.bus_schedule(self,phase,steps)
        return SharedLoop.bus_schedule(self,phase,steps)

    def controller(self,params,device,weights,layout,entry):
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        warp=np.zeros((len(params),2))
        for (i,_),ids in zip(self.arms,layout):
            if i//2:
                freq,amp,phase,relative=self.slow
                params[ids,0]*=freq
                params[ids,1]*=amp
                params[ids,8]+=phase
                params[ids,5]+=relative
            if i%2:
                warp[ids]=self.warp
        return WarpedStroke(params,device,weights,warp)

    def summarize(self,result):
        for (i,lag),row in zip(self.arms,result['rows']):
            row.update(slower=bool(i//2),warped=bool(i%2),touch_age_ms=20*lag)
        result.update(clock=self.args.clock,warp=self.warp,slower_rhythm=self.slow)
        if self.args.clock=='sdk':
            result.update(usb_sha256=self.trace['sha256'],cycle_s=self.trace['cycle_s'])


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--clock',choices=['regular','sdk'],required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    run(args,experiment=Transfer(args))
