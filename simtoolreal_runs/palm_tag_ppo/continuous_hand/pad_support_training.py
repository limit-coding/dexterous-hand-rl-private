"""Train a bounded early pinky adjustment using all five measured pad loads and encoders."""
import argparse
import itertools
import json

from common import here,np,torch
from cycle_speed_training import WarpedStroke
from sequential_pad_loop import PadLoop


class SupportStroke(WarpedStroke):
    def __init__(self,params,device,weights,warp,settings,clock_profile):
        super().__init__(params,device,weights,warp)
        self.amplitude_limit,self.target_load,self.mode=torch.as_tensor(settings,device=device,dtype=torch.float32).T
        self.clock_profile=torch.as_tensor(clock_profile,device=device,dtype=torch.float32)
        self.used=torch.zeros_like(self.phase)
        self.adjustments=[]

    def reference(self,history):
        tick=self.t
        ref=super().reference(history)
        if tick>=105:
            return ref
        # Ease in/out over the first 2.1 s after the hold. Delay neither the reference
        # clock nor the thumb and ring strokes.
        envelope=min(tick/10,1.,(105-tick)/10)
        frame=history[:,-1]
        force=frame[:,-5:].expm1()
        opposite=torch.minimum(force[:,0],force[:,4])
        other=force[:,1:4].amax(1)
        response=(1-opposite/self.target_load).clamp(-1,1)
        # Other contacting fingers can provide support if pinky force is low.
        response=torch.where(response>0,response*(1-other/self.target_load).clamp(0,1),response)
        lag=((frame[:,10]-frame[:,3])*.5).clamp(min=0)
        room=(1-lag/.09).clamp(0,1)
        adjustment=envelope*self.amplitude_limit*torch.where(response>0,response*room,response)
        adjustment=torch.where(self.mode==2,self.clock_profile[tick],adjustment)
        old=ref[:,3].clone()
        ref[:,3]=(old+adjustment).clamp(0,1)
        applied=ref[:,3]-old
        self.used=torch.maximum(self.used,applied.abs())
        self.adjustments.append(applied.detach())
        return ref


class SupportStudy(PadLoop):
    def __init__(self,args):
        super().__init__(args)
        base=[0.,1.,0]
        self.clock_profiles={}
        if args.mode=='fit':
            self.choices=[base]+[[a,g,1] for a,g in itertools.product((.012,.028,.045),(.4,.9,1.6))]
            timings=['scan']
        else:
            prev=json.loads((here/'run'/(args.previous+'.json')).read_text())
            assert prev['seed']!=args.seed
            ranked=sorted(prev['ranking'][1:],key=lambda r:r['score'],reverse=True)
            if args.mode=='select':
                self.choices=[base]+[r['choice'] for r in ranked[:3]]
            else:
                winner=ranked[0]
                self.choices=[base,[*winner['choice'][:2],2],winner['choice']]
                self.clock_profiles=winner['profiles']
            timings=['sync','scan']
        self.settings=[(1,.25,1.5)]*len(self.choices)
        self.arms=list(itertools.product(range(len(self.choices)),timings))
        self.names=[f'support_{i}_{timing}' for i,timing in self.arms]
        self.video_name=self.names[-1]

    def controller(self,params,device,weights,layout,entry):
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        settings=np.empty((len(params),3))
        clocks=np.zeros((105,len(params)),np.float32)
        for (i,timing),ids in zip(self.arms,layout):
            settings[ids]=self.choices[i]
            if self.choices[i][-1]==2:
                clocks[:,ids]=np.asarray(self.clock_profiles[timing])[:,None]
        self.control=SupportStroke(params,device,weights,np.tile(self.warp,(len(params),1)),settings,clocks)
        return self.control

    def sample_touch(self,t,raw):
        obs=super().sample_touch(t,raw)
        if t==0:
            self.alive=torch.ones(self.layout.size,device=obs.device,dtype=torch.bool)
            self.live_window=[]
        elif t<=134:
            self.alive&=~self.sim.reset_buf.bool()
        if 30<=t<135:
            self.live_window.append(self.alive.clone())
        return obs

    def summarize(self,result):
        super().summarize(result)
        values=torch.stack(self.control.adjustments).cpu().numpy()
        live=torch.stack(self.live_window).cpu().numpy()
        assert values.shape==live.shape==(105,self.layout.size)
        result.update(mode=self.args.mode,previous=self.args.previous,ranking=[])
        for i,choice in enumerate(self.choices):
            profiles={}
            scores=[]
            for (j,timing),ids,row in zip(self.arms,self.layout,result['rows']):
                if i!=j:
                    continue
                profile=np.sum(values[:,ids]*live[:,ids],axis=1)/np.maximum(1,live[:,ids].sum(axis=1))
                profiles[timing]=profile.tolist()
                row.update(choice=choice,peak_pinky_adjustment=float(np.max(abs(values[:,ids]))))
                assert row['peak_pinky_adjustment']<=choice[0]+1.e-6
                scores.append(float(np.mean(row['passed'])-.35*np.mean(row['drops'])))
            result['ranking'].append(dict(choice=choice,score=min(scores),by_timing=scores,profiles=profiles))


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['fit','select','validate'],required=True)
    p.add_argument('--previous')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    run(a,experiment=SupportStudy(a))
