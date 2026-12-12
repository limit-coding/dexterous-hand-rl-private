"""Learn a small motor correction only during the handoff, preserving the frozen stroke underneath."""
import argparse
import hashlib
import os
from common import here,np,torch
from residual_ppo import Policy,Rollout,features,MOTORS,LIMIT
from pad_ppo_transfer import PadResidual
from width import Margin
from width_guard import GuardPPO
from late_training import WARM
from surface_bus import run
from pathlib import Path

ZERO=Path(__file__).resolve().parent/'zero.pt'
GROUPS={'reference':[], 'stroke':[2,4,5], 'support':[0,1,3]}
BOUND=.025

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def alpha(tick):
    if tick<210 or tick>=520:
        return 0.
    return min(1.,(tick-205)/25.,(520-tick)/25.)

class WindowRollout(Rollout):
    def update(self):
        assert len(self.rewards)==98 and len(self.records)==62
        self.rewards=self.rewards[36:]
        self.done=self.done[36:]
        return super().update()

class Support(Margin):
    def __init__(self,args):
        super().__init__(args)
        self.branches=[args.branch] if self.fit else list(GROUPS)
        self.names=self.branches[:]
        self.video_name=self.names[-1]
        self.margin=.010
        self.aux_peak=None

    def controller(self,params,device,weights,layout,entry):
        assert list(MOTORS)==GROUPS['stroke']
        assert digest(WARM)=='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
        base=Policy().to(device).eval()
        base.load_state_dict(torch.load(WARM,map_location=device)['model'])
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        ctrl=PadResidual(params,device,weights,{0:base},layout,[(0,'scan')]*len(layout),None,
                         np.tile(self.warp,(len(params),1)))
        models=[]
        self.used=[]
        for branch in self.branches:
            if self.fit:
                path=self.checkpoint(self.args.iteration-1) if self.args.iteration>1 else ZERO
            elif branch=='reference':
                path=ZERO
            else:
                path=self.root/(self.args.prefix+'_'+branch+'_iter%02d.pt'%self.args.final_iteration)
            ck=torch.load(path,map_location=device)
            policy=Policy().to(device).eval()
            policy.load_state_dict(ck['model'])
            self.used.append(dict(file=path.name,sha256=digest(path),iteration=ck['iteration']))
            if self.fit:
                self.trainer=WindowRollout(policy,self.args.iteration,ck if self.args.iteration>1 else None)
                self.trainer.live=self.live
            models.append(policy)
        original=ctrl.reference
        last=torch.zeros((layout.size,3),device=device)
        peak=torch.zeros(layout.size,device=device)
        modifications=torch.zeros_like(peak,dtype=torch.long)
        assigned=[torch.as_tensor(ids,device=device) for ids in layout]
        self.active_decisions=0
        def correction(history):
            tick=ctrl.t+30
            strength=alpha(tick)
            if strength and tick%5==0:
                x=features(history,ctrl.phase,ctrl.t,last)
                if self.fit:
                    last.copy_(self.trainer.act(x,self.live))
                else:
                    for ix,model,branch in zip(assigned,models,self.branches):
                        if branch!='reference':
                            last[ix]=model.actor(x[ix]).tanh()
                self.active_decisions+=1
            target=original(history)
            if strength==0:
                return target
            # Repeat the last sampled correction between motor decisions, with the same 100 ms blend in both paths.
            strength=alpha(tick-tick%5)
            for ix,branch in zip(assigned,self.branches):
                if branch=='reference':
                    continue
                motors=GROUPS[branch]
                apply=BOUND*strength*last[ix]
                if branch=='stroke':
                    parent=LIMIT*ctrl.last[ix]
                    apply=(parent+apply).clamp(-LIMIT,LIMIT)-parent
                before=target[ix[:,None],motors]
                after=(before+apply).clamp(0.,1.)
                target[ix[:,None],motors]=after
                delta=(after-before).abs().amax(1)
                peak[ix]=torch.maximum(peak[ix],delta)
                modifications[ix]+=delta>1e-8
            return target
        ctrl.reference=correction
        self.ctrl=ctrl
        self.aux_peak,self.changed=peak,modifications
        return ctrl

    def summarize(self,result):
        GuardPPO.summarize(self,result)
        assert self.active_decisions==62
        for ids,row,branch in zip(self.layout,result['rows'],self.branches):
            peak=self.aux_peak[ids].max().item()
            count=self.changed[ids].max().item()
            assert peak<=BOUND+1.e-6 and (peak>0)==(branch!='reference')
            assert 0<=count<=310
            row.update(aux_motors=GROUPS[branch],aux_peak=peak,max_frames_changed=count)
        result.update(locked_parent_sha256=digest(WARM),initial_extra_sha256=digest(ZERO),
                      active_decisions=self.active_decisions,last_aux_tick=519,aux_bound=BOUND,
                      readback_envs=self.readback,finger_mu=list(self.args.coefficients[0][1:6]),branch=self.args.branch)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['seed','n','steps','iteration','final-iteration']:
        p.add_argument('--'+k,type=int,default=0)
    for k in ['prefix','out','mode','branch']:
        p.add_argument('--'+k,required=True)
    a=p.parse_args()
    if not ZERO.exists():
        torch.manual_seed(936517)
        tmppath=ZERO.with_suffix('.%d.tmp'%os.getpid())
        torch.save(dict(iteration=0,model=Policy().state_dict()),tmppath)
        tmppath.replace(ZERO)
    a.radius_mm,a.setter,a.variant,a.mm=.5,'spawn','continued',10
    a.arm='guard' if a.mode=='fit' else 'compare'
    assert (a.mode=='fit' and a.steps==520 and a.branch in ['stroke','support']) or (a.mode=='validate' and a.steps>=520 and a.branch=='compare')
    run(a,experiment=Support(a))
