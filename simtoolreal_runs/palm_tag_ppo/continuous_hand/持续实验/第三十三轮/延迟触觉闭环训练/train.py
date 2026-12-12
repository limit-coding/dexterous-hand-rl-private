"""Fine-tune a closed-loop encoder-plus-touch policy with a known additional transport delay."""
import argparse
from common import np,torch
from endurance import Pace
from pad_clearance_ppo import ClearPPO
from sequential_pad_loop import PadLoop
from anatomy import anatomical_groups
from surface_bus import run

class DelayPPO(Pace):
    def __init__(self,a):
        super().__init__(a)
        self.branches=[a.branch] if self.fit else ['warm','ordinary','lagged']
        self.names=self.branches[:]
        self.arms=[(j,'scan') for j in range(len(self.names))]
        self.settings=[(1,.25,1.5)]*len(self.arms)
        self.video_name=self.names[-1]
        a.fixture_xyz_mm=[self.placement]*len(self.arms)
        a.coefficients=[(.1,.65,.5,.5,.35,.5,.8)]*len(self.arms)
    def configure(self,sim,layout):
        ClearPPO.configure(self,sim,layout)
        self.checks=[]
        device=sim.motor_targets.device
        for ids in layout:
            for i in ids:
                gym=sim.gym;env=sim.envs[i]
                h,c=[gym.find_actor_handle(env,name) for name in ('gmh15','cube')]
                hp=gym.get_actor_rigid_shape_properties(env,h);cp=gym.get_actor_rigid_shape_properties(env,c)
                groups=anatomical_groups(sim.pad_body_names,gym.get_actor_rigid_body_shape_indices(env,h))
                expect=np.full(len(hp),.8)
                for group,mu in zip(groups,[.1,.65,.5,.5,.35,.5,.8]):expect[list(group)]=mu
                np.testing.assert_allclose([p.friction for p in hp],expect,atol=1e-6)
                np.testing.assert_allclose([p.friction for p in cp],[.8,.8],atol=1e-6)
                for j,p in enumerate(hp):assert [k for k,v in enumerate(cp) if not(p.filter&v.filter)]==[int(j in groups[0])]
            self.checks.append(len(ids))
        self.buf=torch.zeros((11,layout.size,5),device=device)
        self.stamp=torch.zeros_like(self.buf,dtype=torch.long)
        self.extra_age=torch.zeros((layout.size,5),device=device,dtype=torch.long)
        self.different=torch.zeros(layout.size,device=device,dtype=torch.long)
        self.first_drop=torch.full((layout.size,),-1,device=device,dtype=torch.long)
        self.checked_decisions=0
        old=sim.post_physics_step
        tick=0
        def track():
            nonlocal tick
            old()
            tick+=1
            self.first_drop[(self.first_drop<0)&sim.extras['drop'].bool()]=tick
        sim.post_physics_step=track
    def sample_touch(self,t,raw):
        out=PadLoop.sample_touch(self,t,raw)
        slot=t%11
        self.buf[slot]=self.held
        acquired=(self.read_ticks[t,self.order][:,None]-self.delays).clamp(min=0)
        self.stamp[slot]=acquired
        lag=self.args.lag if t>=600 else 0
        other=(t-lag)%11
        delivered=self.buf[other]
        age=t-self.stamp[other]
        assert lag<=10
        if t in (599,600,605,610,619,self.args.steps-1):
            assert torch.all(age>=lag) and torch.all(self.stamp[other]<=t-lag)
            torch.testing.assert_close(self.stamp[other],(self.read_ticks[t-lag,self.order][:,None]-self.delays).clamp(min=0))
            torch.testing.assert_close(out[:,-1,:-5],raw[:,-1,:-5])
        self.extra_age+=age
        self.different+=(delivered-self.held).abs().amax(1)>1e-6
        self.held=delivered
        out[:,-1,-5:]=delivered
        return out
    def controller(self,params,device,weights,layout,entry):
        ctrl=super().controller(params,device,weights,layout,entry)
        prev=ctrl.reference
        def apply(history):
            if ctrl.t%5==0:
                torch.testing.assert_close(history[:,-1,-5:],self.held,atol=1e-6,rtol=0)
                self.checked_decisions+=1
            return prev(history)
        ctrl.reference=apply
        return ctrl
    def summarize(self,r):
        ClearPPO.summarize(self,r)
        assert self.checked_decisions==(self.args.steps-30)//5
        for j,(row,ids) in enumerate(zip(r['rows'],self.layout)):
            drops=self.first_drop[ids].cpu().numpy()
            np.testing.assert_array_equal(drops>0,row['drops'])
            row.update(first_drop_tick=drops.tolist(),checkpoint_sha256=self.models_used[j]['sha256'],
                delivered_mean_age_ms=(self.extra_age[ids].double().mean(0)*20/self.args.steps).cpu().tolist(),
                changed_frames=self.different[ids].cpu().numpy().tolist())
        assert (self.different.max().item()>0)==(self.args.lag>0)
        r.update(model_files=self.models_used,extra_delivery_lag_ms=20*self.args.lag,delay_from_seconds=12.,
            frozen_seconds=12.,full_mix_at=12.4,checked_actor_inputs=self.checked_decisions,
            readback_envs=self.checks,finger_mu=[.65,.5,.5,.35,.5],palm_pair=[.1,.8])
        if self.fit:assert r['training']['frozen_decisions']==114
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('n','steps','seed','lag','iteration','final-iteration'):p.add_argument('--'+k,type=int,default=0)
    for k in ('mode','prefix','branch','out'):p.add_argument('--'+k,required=True)
    a=p.parse_args();a.radius_mm=.5;a.domain='normal'
    assert a.lag in (0,10)
    assert a.mode=='validate' or a.mode=='fit' and a.branch==('lagged' if a.lag else 'ordinary')
    run(a,experiment=DelayPPO(a))
