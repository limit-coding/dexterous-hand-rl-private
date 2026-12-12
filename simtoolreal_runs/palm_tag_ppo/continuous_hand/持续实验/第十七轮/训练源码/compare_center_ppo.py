"""Run the parent, clearance-only and clearance-plus-translation policies on matched starts."""
import argparse
import hashlib
import itertools
import json

from common import here,np,torch
from bus_feedback_trial import run
from pad_clearance_ppo import ClearPPO
from pad_ppo_transfer import PadResidual
from residual_ppo import Policy
from sequential_pad_loop import PadLoop


class CompareCenter(ClearPPO):
    def __init__(self,args):
        PadLoop.__init__(self,args)
        self.root=here/'run'
        self.fit=False
        self.trainer=None
        self.files=[self.root/'fusion_residualppo13_iter20.pt']
        self.iterations=[20]
        for prefix in ('fusion_clearppo15','fusion_centerppo17'):
            selection=json.loads((self.root/(prefix+'_select.json')).read_text())
            assert selection['seed']!=args.seed
            choice=max(selection['ranking'][1:],key=lambda row:row['score'])
            iteration=choice['iteration']
            assert iteration in (4,8,12)
            self.files.append(self.root/f'{prefix}_iter{iteration:02d}.pt')
            self.iterations.append(iteration)
        self.candidates=[0,1,2]
        self.settings=[(1,.25,1.5)]*3
        self.arms=list(itertools.product(self.candidates,('sync','scan')))
        self.labels=('parent','clearance','center')
        self.names=[f'{self.labels[i]}_{s}' for i,s in self.arms]
        self.video_name=self.names[-1]

    def controller(self,params,device,weights,layout,entry):
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        models={}
        self.digests=[]
        for i,(path,iteration) in enumerate(zip(self.files,self.iterations)):
            ckpt=torch.load(path,map_location=device)
            assert ckpt['iteration']==iteration
            model=Policy().to(device).eval()
            model.load_state_dict(ckpt['model'])
            models[i]=model
            self.digests.append(hashlib.sha256(path.read_bytes()).hexdigest())
        self.ctrl=PadResidual(params,device,weights,models,layout,self.arms,None,np.tile(self.warp,(len(params),1)))
        return self.ctrl

    def summarize(self,result):
        super().summarize(result)
        result.update(checkpoint_files=[p.name for p in self.files],sha256=self.digests,
                      checkpoint_iterations=self.iterations)
        for row,(i,_) in zip(result['rows'],self.arms):
            row['iteration']=self.iterations[i]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    args.mode='compare'
    run(args,experiment=CompareCenter(args))
