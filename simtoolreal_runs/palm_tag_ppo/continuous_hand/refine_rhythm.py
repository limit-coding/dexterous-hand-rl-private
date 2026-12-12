"""Successive physical trials refine the motor pattern, using freshly paired offsets per stage."""
from common import *
from isaacgym import gymtorch
from rhythm import Rhythm
from argparse import ArgumentParser
import json

def pool(args):
    previous=json.loads((here/'run'/args.parent).read_text())[:args.parents]
    center=np.array([r['params'] for r in previous])
    rng=np.random.default_rng(args.seed)
    if args.variants<=len(center):
        return center[:args.variants]
    scales=np.array([.105,.065,.021,.021,.016,.035,.06,.12,.09])*args.scale
    children=center[rng.integers(0,len(center),args.variants-len(center))]+rng.normal(size=(args.variants-len(center),9))*scales
    return np.concatenate([center,children])
@torch.no_grad()
def run(args):
    params=pool(args) if not args.custom else np.array(json.loads((here/'run'/args.custom).read_text()))
    n=args.n
    sim=spin_sim(len(params)*n,args.steps+10)
    ids=torch.arange(sim.num_envs,device='cuda:0')
    sim.reset_idx(ids)
    jitter=np.random.default_rng(args.seed+1).uniform(-.0005,.0005,(n,3))
    sim.root_states[:,1,:3]=sim.cube_position+torch.tensor(np.tile(jitter,(len(params),1)),device=ids.device)
    idx=(2*ids+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(idx),len(ids))
    sim.compute_observations()
    if params.shape[1]>9:
        from hybrid import FeedbackGait
        m=FeedbackGait(np.repeat(params,n,axis=0),ids.device)
    else:
        m=Rhythm(np.repeat(params,n,axis=0),ids.device)
    hand=Hand(sim)
    live=torch.ones_like(ids,dtype=torch.bool)
    drop=torch.zeros_like(live);invalid=torch.zeros_like(live)
    ds=[];poses=[];joints=[];forces=[]
    camera=None
    if args.palm_lane is not None:
        import os
        import cv2
        from camera import PalmCamera
        cv2.setNumThreads(1)
        if not 0 <= args.palm_lane < sim.num_envs:
            raise ValueError('palm lane out of range')
        camera=PalmCamera(Path(os.environ['SIMTOOLREAL_ROOT'])/'code/assets/gmh15',here.parent/'yellow_tags_54mm.json')
        readings=[]

    for t in range(args.steps):
        a=m(hand.read())
        _,_,done,info=sim.step(a)
        ds.append(torch.where(live,info['rotation_toward_goal'],0.).cpu().numpy().copy())
        drop|=live&info['drop'].bool()
        invalid|=live&info['invalid'].bool()
        live &= ~(done.bool()|info['invalid'].bool())
        if camera is not None and t%4==0:
            # Renderer uses the scene transforms. The monitor only receives the pixels.
            lane=args.palm_lane
            q=sim.dof_states[lane,sim.canonical_indices,0].cpu().numpy()
            pose=sim.root_states[lane,1,:7].cpu().numpy()
            image=camera.rgb(q,pose[:3],pose[3:])
            fix,_=camera.estimate(image)
            readings.append(fix if fix is not None else np.full(7,np.nan))
        if args.trace:
            poses.append(sim.root_states[:,1,:7].cpu().numpy().copy())
            joints.append(sim.dof_states[:,sim.canonical_indices,0].cpu().numpy().copy())
            forces.append(sim.contact_forces[:,sim.tip_indices].norm(dim=-1).cpu().numpy().copy())
        if (t+1)%750==0:print('steps',t+1,flush=True)
    if camera is not None:
        camera.renderer.close()
        np.savez_compressed(here/'run'/(args.out+'_palm.npz'),time_s=(1+np.arange(0,args.steps,4))*.02,
                            readings=readings,lane=args.palm_lane)
    d=np.array(ds)
    full=score(d,drop.cpu().numpy(),invalid.cpu().numpy(),live.cpu().numpy())
    rows=[]
    for i,p in enumerate(params):
        vals={k:v[i*n:(i+1)*n] for k,v in full.items()}
        success=(~np.array(vals['drops']))&(~np.array(vals['invalid']))&(np.array(vals['min2'])>=15)&(np.array(vals['turns'])>=args.steps*.002)&(np.array(vals['last10'])>=1)
        rows.append(dict(params=p.tolist(),passed=int(success.sum()),live=n-sum(vals['drops']),turns=vals['turns'],min2=vals['min2'],last10=vals['last10']))
    rows.sort(key=lambda r:(r['passed'],r['live'],np.median(r['min2']),np.median(r['turns'])),reverse=True)
    path=here/'run'/args.out
    path.with_suffix('.json').write_text(json.dumps(rows))
    if args.trace:
        assert len(params)==1 and args.steps==3000
        np.savez_compressed(path.with_suffix('.npz'),pose=poses,joints=joints,forces=forces,offsets=jitter)
        path.with_name(path.stem+'_scores.json').write_text(json.dumps(dict(seed=args.seed+1,results={'rhythm':full})))
    print([(r['passed'],r['live'],round(float(np.median(r['turns'])),2),round(float(np.median(r['min2'])),1)) for r in rows[:8]],flush=True)

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--custom');p.add_argument('--parent');p.add_argument('--parents',type=int,default=6)
    p.add_argument('--out',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--variants',type=int,default=64);p.add_argument('--n',type=int,default=5)
    p.add_argument('--steps',type=int,default=1200);p.add_argument('--scale',type=float,default=1.)
    p.add_argument('--palm-lane',type=int)
    p.add_argument('--trace',action='store_true')
    run(p.parse_args())
