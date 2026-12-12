"""Latch a frozen avoidance policy on hand-only risk, with a permutation-yoked timing control."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
from common import here,np,torch
from guard_fingers import Uneven
from hand_features import predictors
from pad_ppo_transfer import PadResidual
from residual_ppo import Policy
from sequential_pad_loop import PadLoop
from surface_bus import run

src=Path(__file__).resolve().parent
NAMES=['reference','always','hand','yoked']

class GatedActor:
    def __init__(self,base,candidate,model,n,seed):
        self.base,self.candidate,self.model=base,candidate,model
        self.n=n
        self.donor=np.roll(np.arange(n),np.random.default_rng(np.random.SeedSequence([seed,628])).integers(1,n))
        assert np.all(self.donor!=np.arange(n))
        self.trigger=np.full(n,-1)
        self.tick=30
        self.history=deque(maxlen=4)
        self.dose=np.zeros((4,n))
        self.decisions=0
        self.reference_x=[]
        self.risk=[]
    def actor(self,x):
        t=self.tick
        self.tick+=5
        ref=self.base.actor(x)
        if t<195 or t>=520:
            return ref
        n=self.n
        if t<=480:
            self.history.append(x[2*n:3*n].detach().cpu().numpy().copy())
        if 210<=t<=480:
            raw=np.stack(self.history)
            assert raw.shape==(4,n,37)
            feat=predictors(raw,np.arange(t-15,t+1,5),np.full(n,3),np.arange(n))['fused']
            z=np.clip((feat-self.model['mean'])/self.model['scale'],-5,5)
            eta=z@self.model['coef'][1:]+self.model['coef'][0]
            prob=1/(1+np.exp(-np.clip(eta,-80,80)))
            self.trigger[(self.trigger<0)&(prob>=self.model['cut'])]=t
            self.decisions+=1
            self.reference_x.append(raw[:,0].copy())
            self.risk.append(prob.copy())
        if t<210:
            return ref
        start=np.stack([np.full(n,-1),np.full(n,210),self.trigger,self.trigger[self.donor]])
        activation=np.where(start<0,0.,np.clip((t-start+5)/25.,0.,1.))
        activation*=min(1.,(520-t)/25.)
        np.testing.assert_array_equal(activation[2,self.donor],activation[3])
        self.dose+=activation
        alpha=torch.as_tensor(activation.reshape(-1,1),device=x.device,dtype=x.dtype)
        new=self.candidate.actor(x)
        mix=torch.lerp(ref.tanh(),new.tanh(),alpha).clamp(-.9999999,.9999999).atanh()
        return torch.where(alpha==0,ref,torch.where(alpha==1,new,mix))

class Experiment(PadLoop):
    configure=Uneven.configure
    def __init__(self,args):
        super().__init__(args)
        self.names=NAMES
        self.video_name='hand'
        self.arms=[(0,'scan')]*4
        self.settings=[(1,.25,1.5)]
        args.fixture_xyz_mm=[[-.6,6.6,5.1]]*4
        args.coefficients=[(.1,.65,.5,.5,.35,.5,.8)]*4
    def controller(self,params,device,weights,layout,entry):
        self.files=[]
        models=[]
        for name in ['fusion_spawnppo18_iter12.pt','fusion_guardwidth28_w10_iter04.pt']:
            path=here/'run'/name
            ck=torch.load(path,map_location=device)
            p=Policy().to(device).eval()
            p.load_state_dict(ck['model'])
            models.append(p)
            self.files.append(dict(file=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        model_file=src/'frozen.json'
        self.model_sha=hashlib.sha256(model_file.read_bytes()).hexdigest()
        spec=json.loads(model_file.read_text())
        assert spec['fit_seed']==639281 and spec['observation_ticks']==[210,480] and spec['lead_ticks']==20
        self.actor=GatedActor(*models,spec['models']['fused'],self.args.n,self.args.seed)
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        ctrl=PadResidual(params,device,weights,{0:self.actor},layout,self.arms,None,np.tile(self.warp,(len(params),1)))
        np.testing.assert_array_equal(ctrl.ids[0].cpu().numpy(),layout.ravel())
        return ctrl
    def summarize(self,r):
        super().summarize(r)
        actor=self.actor
        assert actor.decisions==55 and actor.tick==self.args.steps and np.all(actor.dose[0]==0)
        assert np.max(abs(actor.dose[2,actor.donor]-actor.dose[3]))==0 and (actor.dose[1]>0).all()
        for row,ids,starts,dose in zip(r['rows'],self.layout,[np.full(self.args.n,-1),np.full(self.args.n,210),
                actor.trigger,actor.trigger[actor.donor]],actor.dose):
            drop=self.first_drop[ids].cpu().numpy()
            np.testing.assert_array_equal(drop>0,row['drops'])
            row.update(first_drop_tick=drop.tolist(),activation_tick=starts.tolist(),activation_dose=dose.tolist())
        np.savez_compressed(here/'run'/(self.args.out+'_risk.npz'),prob=actor.risk,x0=actor.reference_x,
                            donor=actor.donor,seed=self.args.seed)
        r.update(model_files=self.files,predictor_sha256=self.model_sha,readback_envs=self.readback,separated_shapes=self.shape_counts,
                 finger_mu=[.65,.5,.5,.35,.5],decision_count=actor.decisions,blend_last_tick=519)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['n','seed','steps']:
        p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.setter,a.radius_mm='spawn',.5
    run(a,experiment=Experiment(a))
