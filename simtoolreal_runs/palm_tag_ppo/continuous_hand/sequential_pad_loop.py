"""Combine seven encoder channels and quantized fingers at SDK motor read/write times."""
import argparse
import itertools
import json
import numpy as np
from common import here,torch
from cycle_speed_training import WarpedStroke
from heldout_sdk_loop import HeldoutSDK

# Anatomical policy order is thumb, index, middle, ring, pinky.
DELAYS = {'sync': (0,0,0,0,0), 'common40': (2,2,2,2,2), 'scan': (0,4,3,2,1)}


def pad_reading(sim):
    force=sim.contact_forces[:,sim.pad_indices]
    quat=sim.rigid_states[:,sim.pad_indices,3:7]
    xyz,w=-quat[:,:,:3],quat[:,:,3:4]
    delta=2*torch.cross(xyz,force,dim=2)
    local=force+w*delta+torch.cross(xyz,delta,dim=2)
    return ((local*10).round().norm(dim=2)/10).clamp(max=20).log1p()


class PadLoop(HeldoutSDK):
    def __init__(self,args):
        self.args=args
        selected=json.loads((here/'run/fusion_cyclespeed12_select.json').read_text())
        assert selected['seed']!=args.seed
        self.warp=max(selected['rows'][1:], key=lambda r:r['utility'])['setting']
        self.settings=[(0,.25,1.5),(1,.25,1.5)]
        self.arms=list(itertools.product(range(len(self.settings)),DELAYS))
        self.names=[f'warp_{i}_{timing}' for i,timing in self.arms]
        self.video_name=self.names[-1]

    def configure(self,sim,layout):
        self.sim=sim
        self.layout=layout
        assert sim.split_pads and sim.canonical_names[0]=='right_thumb_joint_0'
        assert [sim.pad_body_names[i] for i in sim.pad_indices]==[
            f'right_{f}_tactile_link_0' for f in ('thumb','index','middle','ring','pinky')]
        dev=sim.motor_targets.device
        self.order=torch.as_tensor(np.argsort(layout.ravel())%len(layout[0]),device=dev)
        self.read_ticks=torch.as_tensor(self.reads,device=dev)
        delays=np.empty((layout.size,5),dtype=int)
        for (_,timing),ids in zip(self.arms,layout):
            delays[ids]=DELAYS[timing]
        self.delays=torch.as_tensor(delays,device=dev)
        self.depth=1+int((np.arange(len(self.reads))[:,None]-self.reads).max())+int(delays.max())
        self.history=torch.empty((self.depth,layout.size,5),device=dev)
        self.lanes=torch.arange(layout.size,device=dev)[:,None]
        self.fingers=torch.arange(5,device=dev)
        self.ages=torch.zeros_like(self.delays)
        self.max_age=torch.zeros_like(self.delays)

    def sample_touch(self,t,raw):
        current=pad_reading(self.sim)
        self.history[t%self.depth]=current
        encoder=self.read_ticks[t,self.order][:,None]
        ticks=(encoder-self.delays).clamp(min=0)
        self.held=self.history[ticks%self.depth,self.lanes,self.fingers]
        if t in (0,50,100,self.args.steps-1):
            for (_,timing),ids in zip(self.arms,self.layout):
                lane=int(ids[0])
                for f,lag in enumerate(DELAYS[timing]):
                    k=max(0,int(self.reads[t,0])-lag)
                    assert 0<=t-k<self.depth
                    torch.testing.assert_close(self.held[lane,f],self.history[k%self.depth,lane,f])
        self.ages+=t-ticks
        self.max_age=torch.maximum(self.max_age,t-ticks)
        out=raw.clone()
        out[:,-1,-5:]=self.held
        return out

    def controller(self,params,device,weights,layout,entry):
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        warp=np.zeros((len(params),2))
        tuning=np.empty((len(params),2))
        for (i,_),lanes in zip(self.arms,layout):
            switch,threshold,lag=self.settings[i]
            if switch:
                warp[lanes]=self.warp
            tuning[lanes]=threshold,lag
        ctrl=WarpedStroke(params,device,weights,warp)
        ctrl.threshold,ctrl.lag_steps=torch.as_tensor(tuning,device=device,dtype=torch.float32).T
        return ctrl

    def video_forces(self,ids):
        return self.held[ids].expm1()

    def summarize(self,result):
        due=sum((dt>0).sum(0) for dt,_ in self.events)
        for row,(i,timing),ids in zip(result['rows'],self.arms,self.layout):
            assert row['writes_per_episode_minmax']==[int(due.min()),int(due.max())]
            row.update(setting=self.settings[i],schedule=timing,finger_lag_ms=np.multiply(20,DELAYS[timing]).tolist(),
                       mean_age_ms=(self.ages[ids].double().mean(0)*20/self.args.steps).cpu().tolist(),
                       max_age_ms=(self.max_age[ids].max(0).values*20).cpu().tolist())
        result.update(usb_sha256=self.trace['sha256'],cycle_s=self.trace['cycle_s'],warp=self.warp)


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    run(args,experiment=PadLoop(args))
