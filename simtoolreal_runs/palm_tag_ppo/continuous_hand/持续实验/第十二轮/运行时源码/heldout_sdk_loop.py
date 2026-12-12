"""Replay new, acknowledged 10 Hz motor traffic to test the locked shared-loop policy."""
import argparse
import json
from common import here,np,torch
from paired_bus_clock import clocks
from shared_sensor_loop import SharedLoop


class HeldoutSDK(SharedLoop):
    def bus_schedule(self,phase,steps):
        self.trace=json.loads((here/'run/sdk_clock_heldout12.json').read_text())
        self.reads,self.events=clocks(self.trace,phase,steps)
        self.first=np.argmax(self.reads>0,axis=0)
        return [self.reads]*len(self.arms),[self.events]*len(self.arms)

    def configure(self,sim,layout):
        self.sim=sim
        size=layout.size
        ticks=np.empty((len(self.reads),size),np.int32)
        for (_,lag),ids in zip(self.arms,layout):
            ticks[:,ids]=np.maximum(self.reads-lag,0)
        self.depth=1+int((np.arange(len(ticks))[:,None]-ticks).max())
        device=sim.motor_targets.device
        self.history=torch.empty((self.depth,size,5),device=device)
        self.indices=torch.as_tensor(ticks%self.depth,device=device).long()
        self.ids=torch.arange(size,device=device)

    def sample_touch(self,t,raw):
        self.history[t%self.depth]=self.sim.contact_forces[:,self.sim.tip_indices].norm(dim=-1).clamp(max=20).log1p()
        raw=raw.clone()
        raw[:,-1,-5:]=self.history[self.indices[t],self.ids]
        return raw

    def summarize(self,result):
        # True write jitter is retained. Match physical write counts to the captured schedule.
        due=sum((dt>0).sum(0) for dt,_ in self.events)
        for row,(i,lag) in zip(result['rows'],self.arms):
            assert row['writes_per_episode_minmax']==[int(due.min()),int(due.max())]
            row.update(setting=self.options[i],touch_age_ms=lag*20)
        result.update(mode='sdk_validate',previous=self.args.previous,usb_source=self.trace['source'],
                      usb_sha256=self.trace['sha256'],cycle_s=self.trace['cycle_s'])


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--radius-mm',type=float,default=.5)
    args=p.parse_args()
    args.mode='validate'
    args.previous='fusion_sharedloop12_select'
    run(args,experiment=HeldoutSDK(args))
