"""Three uninterrupted minutes with per-minute and cross-boundary continuity checks."""
import argparse
import json
from common import Hand, here, np, score, spin_sim, torch
from isaacgym import gymtorch
from scipy.spatial.transform import Rotation
from train_grasp_transition import GraspTransition


def measure(delta,first_end,first_drop,first_invalid):
    valid_end=first_end<0
    stats=score(delta,first_drop>=0,first_invalid>=0,valid_end)
    segment=score(delta[-3000:],first_drop>=0,first_invalid>=0,valid_end)
    return dict(min2=stats['min2'],turns=stats['turns'],segment_turns=segment['turns'],
                last10=stats['last10'],drops=stats['drops'],invalid=stats['invalid'],
                passed=(np.asarray(segment['passed']) & (np.asarray(stats['min2'])>=15.)).tolist())


def verify(pose,delta,first_drop,center):
    n=pose.shape[1]
    q=np.concatenate((np.tile([0.,0.,0.,1.],(1,n,1)),pose[:,:,3:]))
    r=Rotation.from_quat(q.reshape(-1,4))
    dx=(r[n:]*r[:-n].inv()).as_rotvec().reshape(len(pose),n,3)[:,:,0]
    escaped=(np.linalg.norm(pose[:,:,:3]-center,axis=2)>.11)|(pose[:,:,2]<.18)
    np.testing.assert_array_equal(np.where(escaped.any(0),escaped.argmax(0)+1,-1),first_drop)
    alive=~np.maximum.accumulate(escaped,axis=0)
    np.testing.assert_allclose(dx[alive],delta[alive],atol=.00015)
    return dx


@torch.no_grad()
def run(args):
    root=here/'run'
    library=json.loads((root/'entry_library8.json').read_text())
    names=('uniform','printed_inertia') if args.print_model else ('fifth','sixth')
    arms=[(p,r) for r in (.5,3.) for p in names]
    rng=np.random.default_rng(args.seed)
    offset=rng.uniform(-1.,1.,(args.n,3))
    layout=rng.permutation(args.n*len(arms)).reshape(len(arms),args.n)
    total=layout.size
    torch.manual_seed(args.seed)
    steps=3000*args.minutes
    sim=spin_sim(total,steps+10)
    device=sim.root_states.device
    ids=torch.arange(total,device=device)
    if args.print_model:
        from print_dynamics_trial import set_cube_dynamics
        estimate=json.loads((root/'printed_cube_inertia.json').read_text())
        masses=[.120 if a=='uniform' else estimate['slicer_mass_g']/1000. for a,_ in arms]
        moments=[m*.054**2/6*(np.ones(3) if a=='uniform' else np.asarray(estimate['diag_ratios_to_uniform']))
                 for m,(a,_) in zip(masses,arms)]
        set_cube_dynamics(sim,layout,masses,moments)
    sim.reset_idx(ids)
    weights=np.empty((total,8))
    for order,(name,radius) in zip(layout,arms):
        idx=torch.as_tensor(order,device=device)
        sim.root_states[idx,1,:3]=sim.cube_position+torch.as_tensor(offset*radius*.001,dtype=torch.float32,device=device)
        weights[order]=library['weights'][library['names'].index('sixth' if args.print_model else name)]
    actors=(ids*2+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(actors),total)
    sim.compute_observations()
    params=json.loads((root/'rhythm_a7.json').read_text())[0]['params']
    ctrl=GraspTransition(np.tile(params,(total,1)),device,weights)
    hand=Hand(sim)
    first_end=torch.full_like(ids,-1)
    first_drop=first_end.clone()
    first_invalid=first_end.clone()
    poses=np.empty((steps,total,7),np.float32)
    delta=np.empty((steps,total),np.float32)
    if args.record_video:
        assert not args.print_model
        video_group=arms.index(('sixth',3.))
        video_ids=torch.as_tensor(layout[video_group],device=device)
        video_joints=np.empty((steps,args.n,len(sim.canonical_indices)),np.float32)
        video_forces=np.empty((steps,args.n,len(sim.tip_indices)),np.float32)
    minutes=[]
    passed=np.ones(total,bool)
    for t in range(steps):
        h=hand.read()
        act=torch.zeros((total,7),device=device) if t<30 else ctrl(h)
        _,_,done,info=sim.step(act)
        live=first_end<0
        first_drop[live & info['drop'].bool()]=t+1
        first_invalid[live & info['invalid'].bool()]=t+1
        delta[t]=torch.where(live,info['rotation_toward_goal'],0.).cpu().numpy()
        first_end[live & (done.bool()|info['invalid'].bool())]=t+1
        poses[t]=sim.root_states[:,1,:7].cpu().numpy()
        if args.record_video:
            video_joints[t]=sim.dof_states[video_ids][:,sim.canonical_indices,0].cpu().numpy()
            video_forces[t]=sim.contact_forces[video_ids][:,sim.tip_indices].norm(dim=-1).cpu().numpy()
        if (t+1)%1000==0:
            print('simulation steps',t+1,flush=True)
        if (t+1)%3000==0:
            end=t+1
            dropped=first_drop.cpu().numpy().copy()
            ended=first_end.cpu().numpy().copy()
            invalid=first_invalid.cpu().numpy().copy()
            m=measure(delta[:end],ended,dropped,invalid)
            for start in range(0,total,48):
                sl=slice(start,start+48)
                dx=verify(poses[:end,sl],delta[:end,sl],dropped[sl],sim.cube_position.cpu().numpy())
                check=measure(dx,ended[sl],dropped[sl],invalid[sl])
                np.testing.assert_array_equal(np.asarray(m['passed'])[sl],check['passed'])
            passed &= np.asarray(m['passed'])
            m['cumulative_passed']=passed.tolist()
            minutes.append(m)
            rows=[(name,radius,int(passed[order].sum()),int((dropped[order]>=0).sum())) for order,(name,radius) in zip(layout,arms)]
            print('verified seconds',end*.02,rows,flush=True)
            data=dict(seed=args.seed,n=args.n,seconds=end*.02,print_model=args.print_model,arms=arms,layout=layout.tolist(),
                      minutes=minutes,first_end=ended.tolist(),first_drop=dropped.tolist(),first_invalid=invalid.tolist())
            (root/(args.out+'_'+str(end//50)+'s.json')).write_text(json.dumps(data,allow_nan=False))
    if args.record_video:
        lanes=layout[video_group]
        viable=np.flatnonzero(passed[lanes])
        if len(viable):
            turns=np.asarray(minutes[-1]['turns'])[lanes[viable]]
            trial=int(viable[np.abs(turns-np.median(turns)).argmin()])
            lane=lanes[trial]
            single={k:[minutes[-1][k][lane]] for k in ('min2','turns','last10')}
            single['passed']=[True]
            video_info=dict(seed=args.seed,original_trial=trial,radius_mm=3.,hold_s=.6,
                            n=args.n,cohort_passed=len(viable),results={'sixth':single})
            (root/(args.out+'_video.json')).write_text(json.dumps(video_info))
            np.savez_compressed(root/(args.out+'_video.npz'),pose=poses[:,lane:lane+1],
                                joints=video_joints[:,trial:trial+1],forces=video_forces[:,trial:trial+1])
    np.savez_compressed(root/(args.out+'_trace.npz'),pose=poses,rotation=delta,layout=layout,unit_offsets=offset)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--minutes',type=int,choices=(3,10),default=3)
    p.add_argument('--record-video',action='store_true')
    p.add_argument('--print-model',action='store_true')
    run(p.parse_args())
