"""Randomize a small motor pulse after an early hand-only risk reading."""
import argparse
import hashlib
import json
from common import here,np,torch
from cycle_speed_training import WarpedStroke
from pad_feedback_trial import PadStudy


def assign_blocks(scores,flag,live,k,seed):
    rng=np.random.default_rng(np.random.SeedSequence([seed,53748]))
    n=len(scores)
    action=np.full(n,-1,int)
    block=np.full(n,-1,int)
    number=0
    for high in (False,True):
        lanes=np.flatnonzero(live&(flag==high))
        order=lanes[np.argsort(scores[lanes],kind='stable')]
        for start in range(0,len(order),k):
            group=order[start:start+k]
            action[group]=rng.permutation(k)[:len(group)]
            if len(group)==k:
                block[group]=number
                number+=1
    return action,block


def fused_features(history):
    frames=history[:,[0,1,3]]
    enc=frames[:,:,:7]
    error=(frames[:,:,7:14]-enc)*.5
    return torch.cat((enc,error,frames[:,:,-5:]),dim=2).flatten(1)


class RiskStroke(WarpedStroke):
    def __init__(self,params,device,weights,warp,study):
        super().__init__(params,device,weights,warp)
        self.study=study
        self.mean,self.scale,self.coef=[torch.as_tensor(study.risk[key],dtype=torch.float32,device=device) for key in ('mean','scale','w')]
        self.offset=torch.zeros((len(params),2),device=device)
        self.peak=torch.zeros_like(self.phase)
        self.triggered=False

    def reference(self,history):
        tick=self.t
        desired=super().reference(history)
        if tick==30:
            assert not self.triggered
            feat=fused_features(history)
            prob=torch.sigmoid(((feat-self.mean)/self.scale).clamp(-5,5)@self.coef[1:]+self.coef[0])
            flag=prob>=self.study.threshold
            self.prob=prob.cpu().numpy()
            self.flag=flag.cpu().numpy()
            self.eligible=self.study.seen.cpu().numpy().copy()
            self.action,self.block=assign_blocks(self.prob,self.flag,self.eligible,len(self.study.choices),self.study.args.seed)
            chosen=np.asarray(self.study.choices)[np.maximum(self.action,0)]
            chosen[self.action<0]=0.
            self.offset.copy_(torch.as_tensor(chosen,device=desired.device,dtype=desired.dtype))
            self.triggered=True
        if 30<tick<70:
            envelope=float(np.sin(np.pi*(tick-30)/40)**2)
            before=desired[:,[3,5]]
            after=(before+envelope*self.offset).clamp(0,1)
            self.peak=torch.maximum(self.peak,(after-before).abs().amax(1))
            desired[:,[3,5]]=after
        return desired


class Experiment(PadStudy):
    def __init__(self,args):
        super().__init__(args)
        assert self.split
        self.arms=[(1,'pad_quantized')]
        self.names=['cycle_1_pad_quantized']
        self.video_name=self.names[0]
        path=here/'run/fusion_padrisk16_model.json'
        frozen=json.loads(path.read_text())
        assert args.seed not in frozen['seeds']
        self.digest=hashlib.sha256(path.read_bytes()).hexdigest()
        first=next(r for r in frozen['checks'] if r['tick']==60)
        self.risk,self.threshold=first['risk'],first['threshold']
        zero=[0.,0.]
        if args.mode=='fit':
            self.choices=[zero]+[[a,b] for a in (-.04,0.,.04) for b in (-.04,0.,.04) if a or b]
        else:
            trial=json.loads((here/'run'/(args.previous+'.json')).read_text())
            assert args.seed!=trial['seed'] and self.digest==trial['risk_sha256']
            ranking=sorted(trial['ranking'][1:],key=lambda r:r['score'],reverse=True)
            self.choices=[zero]+[r['setting'] for r in ranking[:(3 if args.mode=='select' else 1)]]

    def configure(self,sim,layout):
        super().configure(sim,layout)
        self.first_drop=torch.full_like(sim.reset_buf,-1)
        self.alive_phys=torch.ones_like(sim.reset_buf,dtype=torch.bool)
        post=sim.post_physics_step
        step=0
        def measure():
            nonlocal step
            post()
            first=self.alive_phys&sim.extras['drop'].bool()
            self.first_drop[first]=step+1
            self.alive_phys&=~(sim.reset_buf.bool()|sim.extras['invalid'].bool()|first)
            step+=1
        sim.post_physics_step=measure

    def controller(self,params,device,weights,layout,entry):
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        self.ctrl=RiskStroke(params,device,weights,np.tile(self.warp,(len(params),1)),self)
        return self.ctrl

    def summarize(self,result):
        super().summarize(result)
        ids=self.layout[0]
        row=result['rows'][0]
        ctrl=self.ctrl
        drop=self.first_drop[ids].cpu().numpy()
        np.testing.assert_array_equal(drop>=0,row['drops'])
        peak=ctrl.peak[ids].cpu().numpy()
        flag,eligible,action,block,risk=[v[ids] for v in (ctrl.flag,ctrl.eligible,ctrl.action,ctrl.block,ctrl.prob)]
        assert ctrl.triggered and np.all((action<0)==~eligible)
        assert np.all(peak[action<=0]==0) and peak.max()<=.040001
        assert not np.any((drop>0)&(drop<=60)&eligible)
        passed=np.asarray(row['passed'])
        early=(drop>=0)&(drop<=210)
        result.update(mode=self.args.mode,steps=self.args.steps,risk_sha256=self.digest,settings=self.choices,
                      threshold=self.threshold,warning=flag.tolist(),risk=risk.tolist(),eligible=eligible.tolist(),
                      action=action.tolist(),block=block.tolist(),drop_tick=drop.tolist(),peak_offset=peak.tolist(),ranking=[])
        for i,setting in enumerate(self.choices):
            high=flag&eligible&(action==i)&(block>=0)
            if not high.any():
                raise ValueError('No complete high-risk randomization block')
            score=float(np.mean(passed[high])-.6*np.mean(early[high]))
            result['ranking'].append(dict(setting=setting,score=score,n_high=int(high.sum()),
                                          early_drop_high=int(early[high].sum()),passed_high=int(passed[high].sum())))


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['fit','select','validate'],required=True)
    p.add_argument('--previous')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    run(args,experiment=Experiment(args))
