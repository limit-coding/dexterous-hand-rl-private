from isaacgym import gymapi,gymtorch
import argparse,json,time
import cv2
from torch.distributions import Normal
from shared import *
from camera import PalmCamera

class Correction(nn.Module):
    """Bounded adjustment to the pretrained PPO action, initialized to zero."""
    def __init__(self):
        super().__init__()
        self.action=nn.Sequential(nn.Linear(123,96),nn.Tanh(),nn.Linear(96,7),nn.Tanh())
        nn.init.zeros_(self.action[2].weight)
        nn.init.zeros_(self.action[2].bias)
        self.value=nn.Sequential(nn.Linear(123,96),nn.Tanh(),nn.Linear(96,1))
    def mean(self,x):
        return .35*self.action(x)

class Loop:
    def __init__(self,n,seed,steps,mode,out):
        self.n=n
        self.mode=mode
        self.out=out
        self.sim,self.player=make(n,seed,steps+2)
        sim=self.sim
        torch.manual_seed(seed+1)
        offset=(torch.rand(n,3,device='cuda')-.5)*.001
        np.save(out/'offset.npy',offset.cpu().numpy())
        sim.root_states[:,1,:3]=sim.cube_position+offset
        ids=2*torch.arange(n,device='cuda',dtype=torch.int32)+1
        sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(ids),n)
        sim.compute_observations()
        self.cam=PalmCamera('/tmp/lc_gmh15/code/assets/gmh15',here.parent/'yellow_tags_54mm.json')
        self.model=None
        if mode!='hold':
            self.model=Observer().cuda().eval()
            self.model.load_state_dict(torch.load(here/'observer.pt',map_location='cuda:0'))
        self.pose=torch.zeros((n,7),device='cuda')
        self.pose[:,6]=1.
        self.goal=self.pose[:,3:].clone()
        self.ready=torch.zeros(n,device='cuda',dtype=torch.bool)
        self.last=torch.full((n,),-10000,device='cuda')
        self.hand=sim.obs_buf[:,:45].clone()
        self.frame_records=[]
        self.err=[]
        self.t=0

    @torch.no_grad()
    def inputs(self,active,film):
        sim=self.sim
        t=self.t
        h=sim.obs_buf[:,:45]
        if t and self.model is not None:
            prediction=self.model(self.hand,h,self.pose)
            prediction[:,3:]=torch.nn.functional.normalize(prediction[:,3:],dim=1)
            self.pose=torch.where(self.ready[:,None],prediction,self.pose)
        self.hand=h.clone()
        new=torch.zeros_like(self.ready)
        # Object truth is used only to draw the RGB image and to score pose error.
        truth=sim.root_states[:,1,:7]
        if t%4==0:
            geometry=truth.cpu().numpy()
            joints=sim.dof_states[:,sim.canonical_indices,0].cpu().numpy()
            for j in np.flatnonzero(active):
                rgb=self.cam.rgb(joints[j],geometry[j,:3],geometry[j,3:])
                est,found=self.cam.estimate(rgb)
                if est is not None:
                    fix=torch.as_tensor(est,device='cuda',dtype=torch.float32)
                    if torch.dot(fix[3:],self.pose[j,3:])<0: fix[3:]*=-1
                    new[j]=~self.ready[j]
                    self.pose[j]=fix
                    self.last[j]=t
                    self.ready[j]=True
                self.frame_records.append((t,int(j),int(est is not None)))
                if film and j==0 and t<400:
                    rgb=rgb.copy()
                    for _,points in found:
                        cv2.polylines(rgb,[points.astype(np.int32)],True,(60,230,80),2)
                    self.cam.renderer.update_scene(self.cam.data,camera=self.cam.external)
                    img=np.hstack([self.cam.renderer.render(),rgb])
                    cv2.imwrite(str(self.out/'frames'/f'{t:04}.jpg'),cv2.cvtColor(img,cv2.COLOR_RGB2BGR))
        self.goal=update_goal(self.pose,self.goal,new)
        o=visual_obs(sim,sim.obs_buf,self.pose,self.goal)
        base=actor(self.player,o)
        age=(t-self.last).float()*.02
        features=torch.cat([o.clamp(-10,10),base,age[:,None].clamp(max=1)],-1)
        angle=geodesic_angle(truth[:,3:],self.pose[:,3:]).rad2deg()
        pos=(truth[:,:3]-self.pose[:,:3]).norm(dim=1)*1000
        er=torch.stack([pos,angle,age],dim=1).cpu().numpy()
        er[~(active & self.ready.cpu().numpy())]=np.nan
        self.err.append(er)
        return base,features

    def reset(self,ids):
        if not len(ids): return
        self.sim.reset_idx(ids)
        self.sim.compute_observations()
        self.ready[ids]=False
        self.last[ids]=-10000
        self.pose[ids]=0
        self.pose[ids,6]=1
        self.goal[ids]=self.pose[ids,3:]
        for state in self.player.states: state[:,ids]=0

def update(policy,opt,buf,bootstrap):
    f,sample,oldlog,v,reward,keep=[torch.stack(a) for a in zip(*buf)]
    advantage=torch.empty_like(reward)
    tail=torch.zeros_like(bootstrap)
    for i in reversed(range(len(buf))):
        delta=reward[i]+.99*keep[i]*bootstrap-v[i]
        tail=delta+.99*.95*keep[i]*tail
        advantage[i]=tail
        bootstrap=v[i]
    target=(advantage+v).flatten()
    advantage=advantage.flatten()
    advantage=(advantage-advantage.mean())/(advantage.std()+1e-5)
    f,sample,oldlog=f.flatten(0,1),sample.flatten(0,1),oldlog.flatten()
    for _ in range(4):
        for ids in torch.randperm(len(f),device='cuda').split(96):
            obs=f[ids]
            mu=policy.mean(obs)
            dist=Normal(mu,.14)
            ratio=(dist.log_prob(sample[ids]).sum(-1)-oldlog[ids]).exp()
            objective=torch.minimum(ratio*advantage[ids],ratio.clamp(.8,1.2)*advantage[ids])
            value=policy.value(obs).squeeze(-1)
            loss=-objective.mean()+.25*(value-target[ids]).square().mean()+.4*mu.square().mean()
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(),.6);opt.step()

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['train','hold','predict','adapt'])
    parser.add_argument('out')
    parser.add_argument('--n',type=int,default=4)
    parser.add_argument('--seed',type=int,default=931156)
    parser.add_argument('--steps',type=int,default=3000)
    parser.add_argument('--film',action='store_true')
    args=parser.parse_args()
    start=time.monotonic()
    out=here/args.out
    out.mkdir(exist_ok=False);(out/'frames').mkdir()
    train=args.mode=='train'
    cv2.setNumThreads(1)
    env=Loop(args.n,args.seed,320 if train else args.steps,args.mode,out)
    policy=Correction().cuda()
    if args.mode=='adapt': policy.load_state_dict(torch.load(here/'fit/correction.pt',map_location='cuda:0'))
    opt=torch.optim.Adam([dict(params=policy.action.parameters(),lr=.001),dict(params=policy.value.parameters(),lr=.002)])
    active=np.ones(args.n,bool)
    drops=np.zeros(args.n,bool)
    invalid=np.zeros(args.n,bool)
    angles=[];buf=[]
    base,feat=env.inputs(active,args.film)
    for t in range(args.steps):
        with torch.no_grad():
            mu=policy.mean(feat)
            d=Normal(mu,.14)
            sample=d.sample() if train else mu
            correction=sample if train or args.mode=='adapt' else 0
            a=(base+correction).clamp(-1,1)
            a[~env.ready]=0
            _,_,done,info=env.sim.step(a)
            delta=info['rotation_toward_goal'].clone()
            bad=info['invalid'].bool() | ~torch.isfinite(a).all(-1)
            drop=info['drop'].bool().clone()
            keep=~(done.bool()|bad)
            angles.append(np.where(active,delta.cpu().numpy(),0))
            drops|=active & drop.cpu().numpy()
            invalid|=active & bad.cpu().numpy()
            if train:
                reward=(delta/.02).clamp(-3,3)*.1-3.*drop.float()-.03*sample.square().sum(1)
                buf.append((feat,sample,d.log_prob(sample).sum(-1),policy.value(feat).squeeze(-1),reward,keep.float()))
                env.reset((~keep).nonzero(as_tuple=True)[0])
            else:
                active &= keep.cpu().numpy()
            env.t=t+1
            if train or t+1<args.steps:
                base,feat=env.inputs(active,args.film)
        if train and len(buf)==32:
            with torch.no_grad(): boot=policy.value(feat).squeeze(-1)
            update(policy,opt,buf,boot)
            buf=[]
        if (t+1)%160==0: print('steps',t+1,'phase',args.mode,'elapsed_s',round(time.monotonic()-start),flush=True)
    if train:
        assert not buf
        torch.save(policy.state_dict(),out/'correction.pt')
    c=np.concatenate([np.zeros((1,args.n)),np.cumsum(angles,axis=0)])
    turns=c[-1]/(2*np.pi)
    slow=np.degrees((c[100:]-c[:-100]).min(axis=0))
    tail=(c[-1]-c[-min(len(c),501)])/(2*np.pi)
    success=active & ~drops & ~invalid & (turns>=args.steps/500) & (slow>=15) & (tail>=min(1,args.steps/500))
    errs=np.stack(env.err); rec=np.array(env.frame_records)
    np.savez_compressed(out/'trace.npz',errors=errs,records=rec,angles=angles,passes=success,drops=drops)
    result=dict(mode=args.mode,seed=args.seed,n=args.n,seconds=args.steps*.02,steps=args.n*args.steps,elapsed_s=time.monotonic()-start,
        passes=int(success.sum()),drops=int(drops.sum()),turns=turns.tolist(),last10=tail.tolist(),
        pnp_use=float(rec[:,2].mean()),median_mm_deg_age=np.nanmedian(errs.reshape(-1,3),axis=0).tolist(),
        p90_mm_deg_age=np.nanpercentile(errs.reshape(-1,3),90,axis=0).tolist(),min2_deg=slow.tolist())
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)
    env.cam.renderer.close()
run()
