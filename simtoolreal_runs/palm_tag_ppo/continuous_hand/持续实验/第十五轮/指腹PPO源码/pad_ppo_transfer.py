"""Evaluate the frozen PPO correction on encoder and separately quantized pad inputs."""
import argparse
import hashlib
import itertools
import json
from common import here,np,torch
from cycle_speed_training import WarpedStroke
from residual_ppo import Policy,features,MOTORS,LIMIT
from sequential_pad_loop import PadLoop


class PadResidual(WarpedStroke):
    def __init__(self,params,device,weights,models,layout,groups,trainer,warp):
        super().__init__(params,device,weights,warp)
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


class Transfer(PadLoop):
    def __init__(self,args):
        super().__init__(args)
        selection=json.loads((here/'run/fusion_residualppo13_select.json').read_text())
        best=max(selection['ranking'][1:],key=lambda r:r['score'])
        self.iteration=best['iteration']
        assert args.seed!=selection['seed'] and self.iteration==20
        self.settings=[(i%2,.25,1.5) for i in range(4)]
        self.arms=list(itertools.product(range(4),('sync','scan')))
        self.names=[f'ppo_{(i//2)*self.iteration}_warp_{i%2}_{timing}' for i,timing in self.arms]
        self.video_name=self.names[-1]

    def controller(self,params,device,weights,layout,entry):
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        warp=np.zeros((len(params),2))
        for (i,_),lanes in zip(self.arms,layout):
            if i%2:
                warp[lanes]=self.warp
        path=here/'run'/f'fusion_residualppo13_iter{self.iteration:02d}.pt'
        self.digest=hashlib.sha256(path.read_bytes()).hexdigest()
        ckpt=torch.load(path,map_location=device)
        assert ckpt['iteration']==self.iteration
        model=Policy().to(device).eval()
        model.load_state_dict(ckpt['model'])
        groups=[(int(i>=2),s) for i,s in self.arms]
        self.control=PadResidual(params,device,weights,{1:model},layout,groups,None,warp)
        return self.control

    def summarize(self,result):
        super().summarize(result)
        for (i,_),row,ids in zip(self.arms,result['rows'],self.layout):
            peak=float(self.control.peak[ids].max())
            assert (peak==0 if i<2 else 0<peak<=LIMIT+1.e-6)
            row.update(ppo_iteration=self.iteration if i>=2 else 0,peak_motor_residual=peak)
        result['checkpoint_sha256']=self.digest


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    run(args,experiment=Transfer(args))
