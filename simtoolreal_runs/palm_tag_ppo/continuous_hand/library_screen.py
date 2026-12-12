from common import *
from library import Library
from argparse import ArgumentParser
from isaacgym import gymtorch
import json

@torch.no_grad()
def run(args):
    rng=np.random.default_rng(args.seed)
    if args.input:
        pool=[r['params'] for r in json.loads((here/'run'/args.input).read_text())[:args.variants]]
    else:
        pool=[[1,1,.45,.5,.4,1.6,.5,1,.4],[1,.8,0,.4,.4,2,.5,1,.3]]
        for i in range(args.variants-2):
            pool.append([1,rng.uniform(.2,2),rng.choice([0,rng.uniform(.1,1.5)]),rng.uniform(.1,1.2),rng.uniform(.02,.6),
                         rng.uniform(1,3),rng.uniform(.05,1),rng.uniform(.85,1.2),rng.uniform(.12,1.)])
    n=args.n
    sim=spin_sim(len(pool)*n,args.steps+5)
    ids=torch.arange(sim.num_envs,device='cuda:0')
    sim.reset_idx(ids)
    off=rng.uniform(-.0005,.0005,(n,3))
    sim.root_states[:,1,:3]=sim.cube_position+torch.tensor(np.tile(off,(len(pool),1)),device='cuda:0')
    idx=(ids*2+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(idx),len(ids))
    sim.compute_observations()
    lib=Library(np.repeat(pool,n,axis=0),'cuda:0')
    hand=Hand(sim)
    live=torch.ones_like(ids,dtype=torch.bool);drop=~live;bad=~live
    ds=[];poses=[];joints=[];forces=[]
    for t in range(args.steps):
        a=lib(hand.read())
        _,_,done,info=sim.step(a)
        ds.append(torch.where(live,info['rotation_toward_goal'],0.).cpu().numpy().copy())
        drop|=live&info['drop'].bool()
        bad|=live&info['invalid'].bool()
        live &= ~(done.bool()|info['invalid'].bool())
        if args.trace:
            poses.append(sim.root_states[:,1,:7].cpu().numpy().copy())
            joints.append(sim.dof_states[:,sim.canonical_indices,0].cpu().numpy().copy())
            forces.append(sim.contact_forces[:,sim.tip_indices].norm(dim=-1).cpu().numpy().copy())
        if (t+1)%500==0:print('steps',t+1,flush=True)
    s=score(np.array(ds),drop.cpu().numpy(),bad.cpu().numpy(),live.cpu().numpy())
    rows=[]
    for i,p in enumerate(pool):
        v={k:np.array(a[i*n:(i+1)*n]) for k,a in s.items()}
        good=(v['turns']>=args.steps*.002)&(v['min2']>=15)&(v['last10']>=1)&~v['drops']&~v['invalid']
        rows.append(dict(params=p,passed=int(good.sum()),drops=int(v['drops'].sum()),turns=v['turns'].tolist(),min2=v['min2'].tolist()))
    rows.sort(key=lambda a:(a['passed'],-a['drops'],np.median(a['min2']),np.median(a['turns'])),reverse=True)
    path=here/'run'/args.out
    path.with_suffix('.json').write_text(json.dumps(rows))
    if args.trace:
        assert len(pool)==1 and args.steps==3000
        path.with_name(path.stem+'_scores.json').write_text(json.dumps(dict(seed=args.seed,results={'library':s})))
        np.savez_compressed(path.with_suffix('.npz'),pose=poses,joints=joints,forces=forces,offsets=off)
    print([(r['passed'],r['drops'],round(float(np.median(r['turns'])),2)) for r in rows[:6]],flush=True)
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--input');p.add_argument('--variants',type=int,default=20);p.add_argument('--n',type=int,default=5)
    p.add_argument('--steps',type=int,default=850);p.add_argument('--seed',type=int,default=831927);p.add_argument('--out',required=True)
    p.add_argument('--trace',action='store_true');run(p.parse_args())
