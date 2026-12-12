"""Keep or swap each initial encoder+tactile policy after a randomized, paired 12 s landmark."""
import argparse
import hashlib
from common import here,np,torch
from trial import Landmark
from sequential_pad_loop import PadLoop
from residual_ppo import Policy
from pad_ppo_transfer import PadResidual
from surface_bus import run

FILES=['fusion_spawnppo18_iter12.pt','fusion_padtrain22_constant_iter04.pt']
DIGESTS=['44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d','5098b4ab80d5700385b946a3cd3021362a028e0b8729b686d1ea60782f6a0cab']

def assignment(seed,early,st,rank):
    rng=np.random.default_rng(np.random.SeedSequence([seed,early,8418]))
    late=np.full(len(st),-1)
    unit=np.full(len(st),-1)
    count=0
    for val in np.unique(st):
        ix=np.flatnonzero(st==val)
        order=ix[np.lexsort((rng.random(len(ix)),rank[ix]))]
        for i in range(0,len(order),2):
            pair=order[i:i+2]
            late[pair]=rng.permutation(2)[:len(pair)]
            if len(pair)==2:
                unit[pair]=count
                count+=1
    return late,unit


class Part:
    def __init__(self,experiment,models,early,ids):
        self.experiment,self.models,self.early,self.ids=experiment,models,early,ids
        self.calls=0

    def actor(self,x):
        tick=30+5*self.calls
        self.calls+=1
        current=self.models[self.early].actor(x)
        if tick<600:
            return current
        mask=self.experiment.late[self.ids]!=self.early
        a=min(1.,(tick-600+5)/25)
        other=self.models[1-self.early].actor(x)
        alternative=(other if a==1. else torch.lerp(current.tanh(),other.tanh(),a).clamp(-.9999999,.9999999).atanh())
        combined=torch.where(mask[:,None],alternative,current)
        self.experiment.effect[self.ids]=torch.maximum(self.experiment.effect[self.ids],.05*(combined.tanh()-current.tanh()).abs().amax(1))
        return combined


class Switch(Landmark):
    def __init__(self,args):
        super().__init__(args)
        self.names=['early_warm','early_constant']
        self.video_name=self.names[1]
        self.indices=[self.indices[0]]*2
        self.materials=[(.1,.5,.8)]*2
        self.arms=[(3,'scan')]*2
        args.fixture_xyz_mm=[self.placements[self.indices[0]]['shift_mm']]*2
        args.coefficients=self.materials

    def controller(self,params,device,weights,layout,entry):
        models=[]
        for i,(file,digest) in enumerate(zip(FILES,DIGESTS)):
            path=here/'run'/file
            assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
            saved=torch.load(path,map_location=device)
            assert saved['iteration']==(12,4)[i]
            model=Policy().to(device).eval()
            model.load_state_dict(saved['model'])
            models.append(model)
        self.effect=torch.zeros(layout.size,device=device)
        self.late=torch.full((layout.size,),-1,dtype=torch.long,device=device)
        self.records=[]
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        actors={i:Part(self,models,i,torch.as_tensor(ids,device=device)) for i,ids in enumerate(layout)}
        self.ctrl=PadResidual(params,device,weights,actors,layout,[(0,'scan'),(1,'scan')],None,np.tile(self.warp,(len(params),1)))
        original=self.ctrl.reference
        def hybrid(h):
            if self.ctrl.t+30==600:
                for i,ids in enumerate(layout):
                    cum=np.vstack((np.zeros((1,len(ids))),np.rad2deg(self.angles[:,ids].cpu().numpy().astype(float)).cumsum(0)))
                    windows=cum[100:]-cum[:-100]
                    worst=windows.min(0)
                    ended=self.ended[ids].cpu().numpy()
                    st=np.where(ended,0,np.where(worst>=15,2,1))
                    rank=cum[-1]/360+windows[-1]/120
                    late,units=assignment(self.args.seed,i,st,rank)
                    self.records.append(dict(late=late.tolist(),pair=units.tolist(),stratum=st.tolist(),rank=rank.tolist(),
                                             min2=worst.tolist(),turns=(cum[-1]/360).tolist()))
                    self.late[ids]=torch.as_tensor(late,device=device)
            return original(h)
        self.ctrl.reference=hybrid
        return self.ctrl

    def summarize(self,result):
        PadLoop.summarize(self,result)
        for i,(row,ids,design) in enumerate(zip(result['rows'],self.layout,self.records)):
            changed=self.effect[ids].cpu().numpy()
            switched=np.asarray(design['late'])!=i
            assert (changed[~switched]==0).all() and changed[switched].max()>0
            assert changed.max()<=.100001
            drop=self.first_drop[ids].cpu().numpy()
            np.testing.assert_array_equal(drop>0,row['drops'])
            row.update(early=i,pad_mu=.5,shell_mu=.8,palm_mu=.1,cube_mu=.8,first_drop_tick=drop.tolist(),
                       randomized=design,maximum_motor_change_vs_keep=changed.tolist())
        result.update(model_files=FILES,model_sha256=DIGESTS,landmark_seconds=12.,full_switch_seconds=12.4,
                      shift_mm=self.placements[self.indices[0]]['shift_mm'],material_shapes=self.shape_counts)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('seed','n','steps'):
        p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.mode,a.setter,a.radius_mm='validate','spawn',.5
    run(a,experiment=Switch(a))
