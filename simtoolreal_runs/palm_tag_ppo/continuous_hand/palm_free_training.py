"""Fit the first exchange against a matched mixture with and without palm-cube contact."""
import argparse
import itertools
import json

from common import here, np, torch
from palm_contact_test import configure
from train_grasp_transition import GraspTransition


class FirstExchange(GraspTransition):
    def __init__(self,params,device,weights,settings):
        super().__init__(params,device,weights)
        self.settings=torch.as_tensor(settings,device=device,dtype=torch.float32)
        self.thumb_timing=self.p[:,5].clone()

    def reference(self,obs):
        t=self.t*.02
        blend=min(t/.35,1.,max(0.,(3.4-t)/.55))
        self.p[:,5]=self.thumb_timing+blend*self.settings[:,1]
        ref=super().reference(obs)
        if blend>0:
            frame=obs[:,-1]
            # Modulate thumb opposition during transfer. Release is largest with measured
            # thumb load, extra closure is largest when lightly loaded and tracking well.
            force=frame[:,-5].expm1()
            loaded=(force/2.).clamp(0,1)
            gap=((frame[:,11]-frame[:,4])*.5).clamp(min=0)
            bias=self.settings[:,2]
            gate=torch.where(bias>0,(1-loaded)*(1-gap/.10).clamp(0,1),loaded)
            ref[:,4]=(ref[:,4]+bias*blend*gate).clamp(0,1)
        return ref


class PalmMixture:
    def __init__(self,args):
        self.args=args
        default=[0.,0.,0.]
        if args.mode=='fit':
            rng=np.random.default_rng(np.random.SeedSequence([args.seed,46]))
            # Stratified three-dimensional search, including the phase baseline.
            grid=np.column_stack([(rng.permutation(11)+rng.random(11))/11 for _ in range(3)])
            scale=np.array([.12,.11,.055])
            self.options=[default]+((2*grid-1)*scale).tolist()
        else:
            prior=json.loads((here/'run'/(args.previous+'.json')).read_text())
            assert prior['seed']!=args.seed
            ranked=sorted(prior['candidates'][1:],key=lambda v:v['worst_utility'],reverse=True)
            self.options=[default]+[v['setting'] for v in ranked[:(4 if args.mode=='select' else 1)]]
        self.arms=list(itertools.product(range(len(self.options)),('original','palm_cube_pair_disabled')))
        self.names=[f'candidate_{i}_{c}' for i,c in self.arms]
        self.video_name=self.names[-1]

    def configure(self,sim,layout):
        configure(sim,layout,[cond for _,cond in self.arms])

    def controller(self,params,device,weights,layout,entry):
        settings=np.empty((len(params),3))
        for lanes,(i,_) in zip(layout,self.arms):
            settings[lanes]=self.options[i]
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]+settings[:,0]
        return FirstExchange(params,device,weights,settings)

    def summarize(self,result):
        result.update(mode=self.args.mode,previous=self.args.previous,candidates=[])
        for i,setting in enumerate(self.options):
            scores=[]
            for j,cond in enumerate(('original','palm_cube_pair_disabled')):
                row=result['rows'][2*i+j]
                row.update(setting=setting,contact=cond)
                scores.append(float(np.mean(row['passed'])-.35*np.mean(row['drops'])))
            result['candidates'].append(dict(setting=setting,utility=scores,worst_utility=min(scores)))


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['fit','select','validate'],required=True)
    p.add_argument('--previous')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    run(args,experiment=PalmMixture(args))
