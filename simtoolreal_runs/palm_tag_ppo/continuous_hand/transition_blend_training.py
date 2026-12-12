"""Learn how quickly to transfer from the grasp sequence into periodic finger strokes."""
import argparse
import json
from common import here,np,torch
from cycle_speed_training import WarpedStroke


class GripBlend(WarpedStroke):
    def __init__(self,params,device,weights,warp,settings):
        super().__init__(params,device,weights,warp)
        self.duration,self.curve,self.delay=torch.as_tensor(settings,dtype=torch.float32,device=device).T
        self.original=(self.duration==.4)&(self.curve==0)&(self.delay==0)
        self.blend=torch.zeros_like(self.phase)
        self.departure=torch.zeros_like(self.phase)

    def entry_blend(self,history):
        base=super().entry_blend(history)
        t=self.t*.02
        # All allowed settings finish well before the steady-cycle timing starts.
        if t<.65 or t>2.25:
            return base
        h=history[:,-1]
        force=h[:,-5:].expm1()
        opposing_load,opposing=force[:,1:].max(1)
        support=torch.minimum(force[:,0],opposing_load)
        mismatch=.5*(h[:,7:14]-h[:,:7]).abs()
        opposing_gap=mismatch[:,:4].gather(1,opposing[:,None]).flatten()
        tracking=torch.maximum(mismatch[:,5],opposing_gap)
        risk=.5*(1-support/.8).clamp(0,1)+.5*(tracking/.10).clamp(0,1)
        linear=((t-self.p[:,7]-self.delay*risk)/self.duration).clamp(0,1)
        cubic=linear.square()*(3-2*linear)
        self.blend=torch.maximum(self.blend,torch.lerp(linear,cubic,self.curve))
        result=torch.where(self.original,base,self.blend)
        self.departure=torch.maximum(self.departure,(result-base).abs())
        return result


class EntryStudy:
    def __init__(self,args):
        self.args=args
        self.base=[.4,0.,0.]
        root=here/'run'
        source=json.loads((root/'fusion_cyclespeed12_select.json').read_text())
        self.warp=max(source['rows'][1:],key=lambda r:r['utility'])['setting']
        if args.mode=='fit':
            rng=np.random.default_rng(np.random.SeedSequence([args.seed,4971]))
            n=15
            design=np.column_stack([(rng.permutation(n)+rng.random(n))/n for _ in range(3)])
            self.settings=[self.base]+([.20,0.,-.12]+design*[.55,1.,.24]).tolist()
        else:
            prior=json.loads((root/(args.previous+'.json')).read_text())
            assert prior['seed']!=args.seed
            ranking=sorted(prior['rows'][1:],key=lambda r:r['utility'],reverse=True)
            if args.mode=='select':
                self.settings=[self.base]+[r['setting'] for r in ranking[:4]]
            else:
                best=ranking[0]['setting']
                self.settings=[self.base,[*best[:2],0.],best]
        self.names=[f'entry_blend_{i}' for i in range(len(self.settings))]
        self.video_name=self.names[-1]

    def configure(self,sim,layout):
        self.layout=layout

    def controller(self,params,device,weights,layout,entry):
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        assert np.all((params[:,7]>.85)&(params[:,7]<1.35))
        settings=np.empty((len(params),3))
        for setting,ids in zip(self.settings,layout):
            settings[ids]=setting
        warp=np.tile(self.warp,(len(params),1))
        self.control=GripBlend(params,device,weights,warp,settings)
        return self.control

    def summarize(self,result):
        departure=self.control.departure.cpu().numpy()
        for i,(setting,ids,row) in enumerate(zip(self.settings,self.layout,result['rows'])):
            peak=float(departure[ids].max())
            assert (peak==0) if i==0 else (peak>0)
            row.update(setting=setting,max_blend_change=peak,
                       utility=float(np.mean(row['passed'])-.35*np.mean(row['drops'])))
        result.update(mode=self.args.mode,warp=self.warp,previous=self.args.previous)


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['fit','select','validate'],required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--previous')
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    run(args,experiment=EntryStudy(args))
