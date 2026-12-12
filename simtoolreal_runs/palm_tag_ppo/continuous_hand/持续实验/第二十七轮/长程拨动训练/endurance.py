"""Matched 60 s PPO fine-tuning after a frozen 12 s prefix on medium pad friction."""
import argparse
import copy
import hashlib
import math
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
from common import here,np,torch
from pad_ppo_transfer import PadResidual
from residual_ppo import Policy,Rollout
from surface_bus import run
src=Path(__file__).resolve().parent.parent/'padtrain22_src/train.py'
spec=spec_from_file_location('gmh15_pace_pad_training',src)
curr=module_from_spec(spec)
spec.loader.exec_module(curr)
WARM=curr.WARM
LOCKED=114


def blend(j):
    return min(1.,max(0.,(j-LOCKED+1)/5))


class Prefix:
    def __init__(self,warm,trained):
        self.warm,self.trained=warm,trained
        self.count=0

    def actor(self,x):
        a=blend(self.count)
        self.count+=1
        if self.trained is self.warm or a==0:
            return self.warm.actor(x)
        act=self.trained.actor(x)
        if a==1:
            return act
        return torch.lerp(self.warm.actor(x).tanh(),act.tanh(),a).clamp(-.9999999,.9999999).atanh()


class LockedRollout(Rollout):
    def act(self,x,live):
        a=blend(self.calls)
        self.calls+=1
        if a==0:
            return self.warm.actor(x).tanh()
        sampled=super().act(x,live)
        return sampled if a==1 else torch.lerp(self.warm.actor(x).tanh(),sampled,a)

    def update(self):
        assert len(self.records)==self.calls-LOCKED and len(self.rewards)==self.calls
        self.rewards=self.rewards[LOCKED:]
        self.done=self.done[LOCKED:]
        stats=super().update()
        stats['frozen_decisions']=LOCKED
        return stats


class Pace(curr.PadCurriculum):
    def __init__(self,args):
        template=copy.copy(args)
        template.mode,template.iteration,template.branch='fit',1,'constant'
        super().__init__(template)
        self.args=args
        self.fit=args.mode=='fit'
        self.branches=[args.branch] if self.fit else ['warm','ordinary','pace']
        self.candidates=[args.iteration] if self.fit else [0,1,2]
        levels=[.5] if self.fit else [.8,.5,.3]
        self.groups=[(j,k,mu) for k,mu in enumerate(levels) for j in range(len(self.branches))]
        self.arms=[(j,'scan') for j,_,_ in self.groups]
        self.settings=[(1,.25,1.5)]*len(self.branches)
        self.names=['pad%d_%s'%(round(mu*100),self.branches[j]) for j,_,mu in self.groups]
        self.video_name=self.names[0] if self.fit else 'pad50_pace'
        args.fixture_xyz_mm=[self.placement]*len(self.groups)
        args.coefficients=[(.1,mu,.8) for _,_,mu in self.groups]
        args.setter='spawn'

    def configure(self,sim,layout):
        super().configure(sim,layout)
        if not self.fit:
            return
        device=sim.motor_targets.device
        circular=torch.zeros((500,layout.size),device=device)
        short=torch.zeros(layout.size,device=device)
        long=torch.zeros_like(short)
        self.bonus=torch.zeros_like(short)
        self.max_bonus=0.
        self.measured=0
        parent=sim.post_physics_step
        tick=0
        def measure():
            nonlocal tick
            parent()
            tick+=1
            # Retain the pre-treatment prefix in trailing windows. Training loss starts at 12 seconds.
            dx=sim.extras['rotation_toward_goal'].nan_to_num()
            slot=(tick-1)%500
            short.add_(dx-circular[(slot-100)%500])
            long.add_(dx-circular[slot])
            circular[slot]=dx
            if tick>=605 and tick%5==0:
                self.measured+=1
                if self.args.branch=='pace':
                    continuity=((short-math.radians(15))/math.radians(15)).clamp(0,1)
                    speed=((long/(2*math.pi)-.7)/.3).clamp(0,1)
                    bonus=.20*continuity*speed*self.live
                    self.trainer.rewards[-1].add_(bonus)
                    self.bonus.add_(bonus)
        sim.post_physics_step=measure

    def controller(self,params,device,weights,layout,entry):
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        warm=Policy().to(device).eval()
        ck=torch.load(WARM,map_location=device)
        assert ck['iteration']==12 and hashlib.sha256(WARM.read_bytes()).hexdigest()=='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
        warm.load_state_dict(ck['model'])
        models={}
        self.models_used=[]
        for idx,branch in zip(self.candidates,self.branches):
            it=self.args.iteration-1 if self.fit else self.args.final_iteration
            if branch=='warm' or it==0:
                file=WARM
            elif self.fit:
                file=self.checkpoint(it)
            else:
                file=self.root/(self.args.prefix+'_'+branch+'_iter%02d.pt'%it)
            saved=torch.load(file,map_location=device)
            assert saved['iteration']==(12 if file==WARM else it)
            model=Policy().to(device).eval()
            model.load_state_dict(saved['model'])
            models[idx]=Prefix(warm,warm if file==WARM else model)
            self.models_used.append(dict(file=file.name,iteration=saved['iteration'],sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
            if self.fit:
                self.trainer=LockedRollout(model,idx,saved if it else None)
                self.trainer.calls=0
                self.trainer.warm=warm
                self.trainer.live=self.live
        groups=[(self.candidates[j],mode) for j,mode in self.arms]
        self.ctrl=PadResidual(params,device,weights,models,layout,groups,self.trainer,np.tile(self.warp,(len(params),1)))
        return self.ctrl

    def summarize(self,result):
        super().summarize(result)
        result.update(frozen_seconds=12.,full_mix_at=12.4,target_short_deg=[15,30],
                      target_long_turns=[.7,1.],bonus_cap=.20,training_material=.5)
        if self.fit:
            assert self.measured==(self.args.steps-600)//5
            added=self.bonus.detach().cpu().numpy()
            assert added.min()>=0 and added.max()<=.20001*self.measured
            assert (added.max()>0)==(self.args.branch=='pace')
            result.update(total_bonus_per_start=added.tolist(),post_landmark_decisions=self.measured)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('seed','n','steps','iteration','final-iteration'):
        p.add_argument('--'+k,type=int,default=0)
    for k in ('mode','branch','prefix','out'):
        p.add_argument('--'+k,required=True)
    a=p.parse_args()
    assert (a.mode=='fit' and a.iteration>0 and a.branch in ['ordinary','pace']) or (a.mode=='validate' and a.final_iteration>0 and a.branch=='compare')
    a.radius_mm=.5
    run(a,experiment=Pace(a))
