"""Train an encoder and fingertip policy over the frozen stroke in the shared 10 Hz driver."""
import argparse
import itertools
import json
import math
from common import here,np,torch
from residual_ppo import Policy,Rollout,features,MOTORS,LIMIT
from shared_sensor_loop import SharedLoop
from train_grasp_transition import GraspTransition


class ResidualControl(GraspTransition):
    def __init__(self,params,device,weights,models,layout,groups,trainer):
        super().__init__(params,device,weights)
        self.models,self.trainer = models,trainer
        self.ids = {key:torch.as_tensor(np.concatenate([ids for ids,(c,_) in zip(layout,groups) if c==key]),
                                        device=device) for key in models}
        self.last = torch.zeros((len(params),3),device=device)
        self.peak = torch.zeros(len(params),device=device)

    def reference(self,history):
        if self.t%5 == 0:
            x = features(history,self.phase,self.t,self.last)
            if self.trainer is not None:
                self.last = self.trainer.act(x,self.trainer.live)
            else:
                for key,model in self.models.items():
                    ids = self.ids[key]
                    self.last[ids] = model.actor(x[ids]).tanh()
        ref = super().reference(history)
        old = ref[:,MOTORS]
        new = (old+LIMIT*self.last).clamp(0,1)
        self.peak = torch.maximum(self.peak,(new-old).abs().amax(1))
        ref[:,MOTORS] = new
        return ref


class Study(SharedLoop):
    def __init__(self,args):
        self.args=args
        self.root=here/'run'
        self.fit=args.mode=='fit'
        if self.fit:
            self.candidates=[args.iteration]
        elif args.mode=='select':
            self.candidates=[0,5,10,20]
        else:
            prior=json.loads((self.root/(args.prefix+'_select.json')).read_text())
            assert prior['seed']!=args.seed
            self.candidates=[0,max(prior['ranking'][1:],key=lambda r:r['score'])['iteration']]
        self.arms=list(itertools.product(self.candidates,(0,2)))
        self.names=[f'ppo_{i}_touch_age_{lag*20}ms' for i,lag in self.arms]
        self.video_name=self.names[-1]
        self.trainer=None

    def configure(self,sim,layout):
        super().configure(sim,layout)
        self.layout=layout
        if not self.fit:
            return
        device=sim.motor_targets.device
        self.live=torch.ones(layout.size,dtype=torch.bool,device=device)
        self.window=torch.zeros((100,layout.size),device=device)
        self.net=torch.zeros(layout.size,device=device)
        self.chunk=torch.zeros_like(self.net)
        self.terminal=torch.zeros_like(self.live)
        self.step=0
        original=sim.post_physics_step
        def observe():
            original()
            info=sim.extras
            t=self.step
            dx=torch.where(self.live,info['rotation_toward_goal'].nan_to_num(),0.)
            self.net += dx-self.window[t%100]
            self.window[t%100]=dx
            end=self.live & (sim.reset_buf.bool()|info['invalid'].bool()|info['drop'].bool())
            if t>=30:
                self.chunk+=dx
                self.terminal|=end
                if (t-30+1)%5==0:
                    reward=4*self.chunk.clamp(-.35,.35)-1.5*(-self.chunk).clamp(0,.35)
                    if t>=99:
                        reward-=.55*((math.radians(15)-self.net)/math.radians(15)).clamp(0,1)
                    reward-=7*self.terminal.float()
                    self.trainer.rewards.append(reward)
                    self.trainer.done.append(self.terminal.clone())
                    self.chunk.zero_()
                    self.terminal.zero_()
            self.live.logical_and_(~end)
            self.step+=1
        sim.post_physics_step=observe

    def checkpoint(self,iteration):
        return self.root/f'{self.args.prefix}_iter{iteration:02d}.pt'

    def controller(self,params,device,weights,layout,entry):
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        models={}
        for i in self.candidates:
            if i==0:
                continue
            model=Policy().to(device)
            source = i-1 if self.fit else i
            previous=None
            if source:
                previous=torch.load(self.checkpoint(source),map_location=device)
                assert previous['iteration']==source
                model.load_state_dict(previous['model'])
            models[i]=model
            if self.fit:
                self.trainer=Rollout(model,i,previous)
                self.trainer.live=self.live
        self.control=ResidualControl(params,device,weights,models,layout,self.arms,self.trainer)
        return self.control

    def summarize(self,result):
        a=self.args
        result.update(mode=a.mode,prefix=a.prefix,ranking=[])
        for i in self.candidates:
            scores=[]
            for k,((candidate,lag),ids,row) in enumerate(zip(self.arms,self.layout,result['rows'])):
                if candidate!=i:
                    continue
                peak=float(self.control.peak[ids].max())
                assert peak<=LIMIT+1.e-6 and (candidate!=0 or peak==0)
                row.update(iteration=i,touch_age_ms=lag*20,peak_motor_residual=peak)
                scores.append(float(np.mean(row['passed'])-.35*np.mean(row['drops'])))
            result['ranking'].append(dict(iteration=i,by_age=scores,score=min(scores)))
        if self.fit:
            assert len(self.trainer.rewards)==(a.steps-30)//5
            result['training']=self.trainer.update()
            result['training']['iteration']=a.iteration
            path=self.checkpoint(a.iteration)
            tmp=path.with_suffix('.tmp')
            torch.save(dict(iteration=a.iteration,seed=a.seed,model=self.trainer.model.state_dict(),
                            optimizer=self.trainer.optimizer.state_dict()),tmp)
            tmp.replace(path)


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['fit','select','validate'],required=True)
    p.add_argument('--iteration',type=int,default=0)
    p.add_argument('--prefix',required=True)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    assert args.steps>=100 and (args.steps-30)%5==0
    assert (args.mode=='fit')==(args.iteration>0)
    run(args,experiment=Study(args))
