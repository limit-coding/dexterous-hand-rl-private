"""Train the first handoff while returning to the same frozen PPO after 4.6 seconds."""
import argparse,copy,hashlib
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
from common import here,np,torch
from residual_ppo import Policy,Rollout
from pad_ppo_transfer import PadResidual
from surface_bus import run
src=Path(__file__).resolve().parent
spec=spec_from_file_location('start_curriculum',src.parent/'padtrain22_src/train.py')
mod=module_from_spec(spec)
spec.loader.exec_module(mod)
PARENT=src/'fusion_padtrain22_constant_iter04.pt'

def alpha(j):
    return min(1.,max(0.,(40-j)/5.))

class Actor:
    def __init__(self,base,candidate):
        self.base,self.candidate,self.count=base,candidate,0
    def actor(self,x):
        a=alpha(self.count)
        self.count+=1
        if self.base is self.candidate or a==0:
            return self.base.actor(x)
        delta=self.candidate.actor(x)
        if a==1:
            return delta
        return torch.lerp(self.base.actor(x).tanh(),delta.tanh(),a).clamp(-.9999999,.9999999).atanh()

class Train(Rollout):
    def act(self,x,live):
        a=alpha(len(self.records))
        assert a>0
        sampled=super().act(x,live)
        return sampled if a==1 else torch.lerp(self.base.actor(x).tanh(),sampled,a)

class Entry(mod.PadCurriculum):
    def __init__(self,args):
        dummy=copy.copy(args)
        dummy.mode,dummy.iteration,dummy.branch='fit',1,'constant'
        super().__init__(dummy)
        self.args=args
        self.fit=args.mode=='fit'
        self.branches=[args.branch] if self.fit else ['base','ordinary','entry']
        self.candidates=[args.iteration] if self.fit else [0,1,2]
        self.groups=[(j,0,.5) for j in range(len(self.branches))]
        self.arms=[(j,'scan') for j,_,_ in self.groups]
        self.settings=[(1,.25,1.5)]*len(self.branches)
        self.names=['pad50_'+b for b in self.branches]
        self.video_name=self.names[-1]
        args.fixture_xyz_mm=[self.placement]*len(self.branches)
        args.coefficients=[(.1,.5,.8)]*len(self.branches)
        args.setter='spawn'

    def checkpoint(self,i):
        return self.root/(self.args.prefix+'_iter%02d.pt'%i) if i else PARENT

    def configure(self,sim,layout):
        super().configure(sim,layout)
        if not self.fit:
            return
        dev=sim.motor_targets.device
        buf=torch.zeros((100,layout.size),device=dev)
        total=torch.zeros_like(buf[0])
        worst=torch.full_like(total,float('inf'))
        self.bonus=torch.zeros_like(total)
        parent=sim.post_physics_step
        tick=0
        def record():
            nonlocal tick
            parent()
            tick+=1
            dx=sim.extras['rotation_toward_goal'].nan_to_num()
            slot=(tick-1)%100
            total.add_(dx-buf[slot])
            buf[slot]=dx
            if tick>=100:
                worst.copy_(torch.minimum(worst,total))
                if tick%5==0 and self.args.branch=='entry':
                    # Avoid heavy penalties once a trajectory is irrecoverable. Reward progress each window.
                    inc=.15*((torch.rad2deg(total)-10)/20).clamp(0,1)*self.live
                    if tick==210:
                        inc+=1.5*self.live*(torch.rad2deg(worst)>=15.)
                    self.trainer.rewards[-1].add_(inc)
                    self.bonus.add_(inc)
        sim.post_physics_step=record

    def controller(self,params,device,weights,layout,entry):
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        assert hashlib.sha256(PARENT.read_bytes()).hexdigest()=='5098b4ab80d5700385b946a3cd3021362a028e0b8729b686d1ea60782f6a0cab'
        base=Policy().to(device).eval()
        base.load_state_dict(torch.load(PARENT,map_location=device)['model'])
        models={}
        self.models_used=[]
        for key,branch in zip(self.candidates,self.branches):
            if self.fit:
                f=self.checkpoint(key-1)
            elif branch=='base':
                f=PARENT
            else:
                f=self.root/(self.args.prefix+'_'+branch+'_iter%02d.pt'%self.args.final_iteration)
            ck=torch.load(f,map_location=device)
            candidate=Policy().to(device).eval()
            candidate.load_state_dict(ck['model'])
            models[key]=Actor(base,base if f==PARENT else candidate)
            self.models_used.append(dict(file=f.name,iteration=ck['iteration'],sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
            if self.fit:
                self.trainer=Train(candidate,key,ck if key>1 else None)
                self.trainer.base,self.trainer.live=base,self.live
        groups=[(self.candidates[j],timing) for j,timing in self.arms]
        self.ctrl=PadResidual(params,device,weights,models,layout,groups,self.trainer,np.tile(self.warp,(len(params),1)))
        return self.ctrl

    def summarize(self,result):
        super().summarize(result)
        result.update(parent_checkpoint=PARENT.name,only_changes_before_seconds=4.6,full_strength_until_seconds=4.2)
        if self.fit:
            bonus=self.bonus.detach().cpu().numpy()
            assert bonus.max()<=5.551 and (bonus.max()>0)==(self.args.branch=='entry')
            result['early_bonus_by_start']=bonus.tolist()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('seed','steps','n','iteration','final-iteration'):
        p.add_argument('--'+k,type=int,default=0)
    for k in ('out','prefix','branch','mode'):
        p.add_argument('--'+k,required=True)
    a=p.parse_args()
    assert (a.mode=='fit' and a.steps==230 and a.iteration>0) or (a.mode=='validate' and a.final_iteration>0)
    a.radius_mm=.5
    run(a,experiment=Entry(a))
