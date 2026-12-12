"""Deliver asynchronous encoder readings while preserving the command and tactile channels."""
from common import np, torch


class CadencedHand:
    def __init__(self,schedule,device,prediction_lanes=()):
        steps,lanes=schedule.shape
        self.depth=int((np.arange(steps)[:,None]-schedule).max())+1
        self.ticks=torch.as_tensor(schedule,device=device).long()
        self.lanes=torch.arange(lanes,device=device)
        self.predict=torch.zeros(lanes,device=device,dtype=torch.bool)
        if len(prediction_lanes):
            self.predict[torch.as_tensor(prediction_lanes,device=device)]=True
        self.buf=torch.empty((self.depth,lanes,7),device=device)
        self.last_tick=torch.zeros_like(self.lanes)
        self.velocity=torch.zeros((lanes,7),device=device)
        self.last=None
        self.history=None

    def read(self,t,raw):
        current=raw[:,-1].clone()
        self.buf[t%self.depth]=current[:,:7]
        sample_tick=self.ticks[t]
        observed=self.buf[sample_tick%self.depth,self.lanes]
        if self.last is None:
            self.last=observed
        gap=sample_tick-self.last_tick
        self.velocity=torch.where((gap>0)[:,None],(observed-self.last)/gap.clamp(min=1)[:,None],self.velocity)
        correction=(self.velocity*(t-sample_tick).clamp(max=3)[:,None]).clamp(-.05,.05)
        current[:,:7]=(observed+self.predict[:,None]*correction).clamp(-1,1)
        self.last,self.last_tick=observed,sample_tick
        self.history=(current[:,None].repeat(1,11,1) if self.history is None else
                      torch.cat((self.history[:,1:],current[:,None]),1))
        return self.history[:,[0,5,8,10]]
