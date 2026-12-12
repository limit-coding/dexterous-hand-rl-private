"""Paired motor policies with encoder + five pad magnitudes, with or without signed force direction."""
import argparse
import copy
import hashlib

from common import here,np,torch
from pad_ppo_transfer import PadResidual
from residual_ppo import Policy,Rollout
from surface_bus import run
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path

source=Path(__file__).resolve().parent.parent/'padtrain22_src/train.py'
spec=spec_from_file_location('gmh15_pad_curriculum',source)
curriculum=module_from_spec(spec)
spec.loader.exec_module(curriculum)
PadCurriculum,WARM=curriculum.PadCurriculum,curriculum.WARM

PREFIX='fusion_vectorppo25_'
VARIANTS=('magnitude','direction')


class ExpandedPolicy(Policy):
    def __init__(self,ck):
        super().__init__()
        original=ck['model']['actor.0.weight'].shape[1]==37
        if original:
            self.load_state_dict(ck['model'])
        for network in (self.actor,self.critic):
            old=network[0]
            layer=torch.nn.Linear(52,old.out_features)
            with torch.no_grad():
                layer.weight[:,:37].copy_(old.weight)
                layer.weight[:,37:].zero_()
                layer.bias.copy_(old.bias)
            network[0]=layer
        if not original:
            self.load_state_dict(ck['model'])


class BoundActor:
    def __init__(self,experiment,model,ids,variant):
        self.experiment,self.model,self.ids,self.variant=experiment,model,ids,variant

    def actor(self,x):
        return self.model.actor(self.experiment.inputs(x,self.ids,self.variant))


class DirectionRollout(Rollout):
    def act(self,x,live):
        return super().act(self.experiment.inputs(x,None,self.variant),live)


class DirectionExperiment(PadCurriculum):
    def __init__(self,args):
        # Reuse material, placement, reward and transport checks of the matched pad trials.
        template=copy.copy(args)
        template.mode='fit'
        template.branch='varied'
        template.iteration=1
        super().__init__(template)
        self.args=args
        self.fit=args.mode=='fit'
        self.branches=[args.branch] if self.fit else ['warm',*VARIANTS]
        self.candidates=[args.iteration] if self.fit else [0,1,2]
        self.groups=[(j,slot,mu) for slot,mu in enumerate([.8,.5,.35] if self.fit else [.8,.5,.3])
                     for j in range(len(self.branches))]
        self.arms=[(j,'scan') for j,_,_ in self.groups]
        self.settings=[(1,.25,1.5)]*len(self.branches)
        self.names=['pad%d_%s'%(round(mu*100),self.branches[j]) for j,_,mu in self.groups]
        self.video_name=self.names[-1] if self.fit else 'pad50_direction'
        args.fixture_xyz_mm=[self.placement]*len(self.groups)
        args.coefficients=[(.1,mu,.8) for _,_,mu in self.groups]
        args.setter='spawn'

    def configure(self,sim,layout):
        super().configure(sim,layout)
        self.xyz_history=torch.empty((self.depth,layout.size,5,3),device=self.history.device)
        self.error=torch.zeros((),device=self.history.device)
        self.vector_peak=torch.zeros_like(self.error)
        self.input_calls=0

    def sample_touch(self,t,raw):
        result=super().sample_touch(t,raw)
        force=self.sim.contact_forces[:,self.sim.pad_indices]
        quat=self.sim.rigid_states[:,self.sim.pad_indices,3:7]
        inverse=-quat[:,:,:3]
        v=2*torch.cross(inverse,force,dim=2)
        local=force+quat[:,:,3:4]*v+torch.cross(inverse,v,dim=2)
        self.xyz_history[t%self.depth]=(local*10).round()/10
        if t>=30 and t%5==0:
            ticks=(self.read_ticks[t,self.order][:,None]-self.delays).clamp(min=0)
            xyz=self.xyz_history[ticks%self.depth,self.lanes,self.fingers]
            norm=xyz.norm(dim=2,keepdim=True)
            self.magnitude=norm.clamp(max=20).log1p().squeeze(2)
            self.vector=(xyz/norm.clamp_min(1.e-8)*self.magnitude.unsqueeze(2)).flatten(1)
        return result

    def inputs(self,x,ids,variant):
        vector=self.vector if ids is None else self.vector[ids]
        magnitude=self.magnitude if ids is None else self.magnitude[ids]
        self.error=torch.maximum(self.error,(magnitude-x[:,14:19]).abs().max())
        self.vector_peak=torch.maximum(self.vector_peak,vector.abs().max())
        self.input_calls+=1
        extra=vector if variant=='direction' else torch.zeros_like(vector)
        return torch.cat((x,extra),dim=1)

    def controller(self,params,device,weights,layout,entry):
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        models={}
        self.models_used=[]
        for j,(key,branch) in enumerate(zip(self.candidates,self.branches)):
            previous=self.args.iteration-1 if self.fit else self.args.final_iteration
            if branch=='warm' or previous==0:
                path=WARM
            elif self.fit:
                path=self.checkpoint(previous)
            else:
                path=self.root/(self.args.prefix+'_'+branch+'_iter%02d.pt'%previous)
            ck=torch.load(path,map_location='cpu')
            if path==WARM:
                assert ck['iteration']==12
            else:
                assert ck['iteration']==previous
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if path==WARM:
                assert digest=='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
            model=ExpandedPolicy(ck).to(device)
            if self.fit:
                self.trainer=DirectionRollout(model,key,ck if previous else None)
                self.trainer.experiment=self
                self.trainer.variant=branch
                self.trainer.live=self.live
            ids=torch.as_tensor(np.concatenate([a for a,(idx,_) in zip(layout,self.arms) if idx==j]),device=device)
            models[key]=BoundActor(self,model,ids,branch)
            self.models_used.append(dict(file=path.name,iteration=ck['iteration'],sha256=digest))
        groups=[(self.candidates[j],mode) for j,mode in self.arms]
        self.ctrl=PadResidual(params,device,weights,models,layout,groups,self.trainer,np.tile(self.warp,(len(params),1)))
        return self.ctrl

    def summarize(self,result):
        super().summarize(result)
        assert self.input_calls==len(self.branches)*(self.args.steps-30)//5
        assert self.error.item()<2.e-5 and self.vector_peak.item()>0.
        for row,(j,_,_) in zip(result['rows'],self.groups):
            row['direction_supplied']=self.branches[j]=='direction'
        if self.fit:
            change=self.trainer.model.actor[0].weight[:,37:].detach().abs().max().item()
            assert change>0 if self.args.branch=='direction' else change==0
            result['direction_weights_max_abs']=change
        result.update(input_calls=self.input_calls,vector_magnitude_max_error=self.error.item(),
                      signed_components_peak=self.vector_peak.item(),policy_input_size=52,
                      force_direction_frame='local quantized fingertip XYZ, normalized to clipped log magnitude')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('seed','n','steps','iteration','final-iteration'):
        p.add_argument('--'+k,type=int,default=0)
    for k in ('branch','mode','out','prefix'):
        p.add_argument('--'+k,required=True)
    a=p.parse_args()
    assert (a.mode=='fit' and a.branch in VARIANTS and a.iteration>0) or (a.mode=='validate' and a.branch=='compare' and a.final_iteration>0)
    a.radius_mm=.5
    run(a,experiment=DirectionExperiment(a))
