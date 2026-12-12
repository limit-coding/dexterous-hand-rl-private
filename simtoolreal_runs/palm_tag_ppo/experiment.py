"""Paired first-episode evaluation of frozen 28,600 PPO with live palm RGB feedback."""
from isaacgym import gymapi,gymtorch
import argparse
from pathlib import Path
import sys
import time
import json
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from camera import PalmCamera

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'supermimic_spin'))
from physics import RotEnv,EnvCfg
from deployment.rl_player import RlPlayer
from isaacgymenvs.tasks.gmh15_cube_terms import axis_angle_quat, quat_multiply, geodesic_angle

from isaacgymenvs.utils.torch_jit_utils import quat_apply

def keypoints(sim,q,pos):
    n=len(q)
    axes=sim.keypoint_offsets.expand(n,8,3).reshape(-1,3)
    return quat_apply(q[:,None,:].expand(n,8,4).reshape(-1,4),axes).reshape(n,8,3)+pos[:,None,:]

def run():
    p=argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('--trials',type=int,default=8)
    p.add_argument('--seconds',type=int,default=60)
    p.add_argument('--seed',type=int,default=728651)
    p.add_argument('--reverse',action='store_true')
    p.add_argument('--ideal',action='store_true',help='Check the same observation builder at full rate and 12.5 Hz using exact poses')
    args=p.parse_args()
    start=time.monotonic()
    out=here/args.out
    out.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    n=args.trials
    device=torch.device('cuda:0')
    if args.reverse:
        from omegaconf import OmegaConf
        from deployment.rl_player_utils import read_cfg_omegaconf
        branch=here.parent/'gmh15_sequence/symmetric30'
        sys.path.insert(0,str(branch))
        from task import SymmetricCycle
        ck=branch/'training_loop/checkpoints/45000'
        config=ck/'config.yaml'
        model=ck/'model.pth'
        settings=read_cfg_omegaconf(str(config),str(device))
        OmegaConf.set_struct(settings,False)
        settings.task.env.update(dict(numEnvs=3*n,episodeLength=50*args.seconds+2))
        sim=SymmetricCycle(OmegaConf.to_container(settings.task,resolve=True),str(device),str(device),-1,True)
        sim.reset()
    else:
        env=RotEnv(EnvCfg(3*n,'cuda:0',episode_steps=50*args.seconds+2))
        sim=env.sim
        ck=here.parent/'stable60_v2'
        config=ck/'run/runs/00_GMH15CubeV2_measured7_s0/config.yaml'
        model=ck/'checks/28600/model.pth'
    player=RlPlayer(sim.num_obs,sim.num_acts,str(config),str(model),str(device),num_envs=3*n)
    assert sim.obs_mode=='full' and sim.num_obs==115 and sim.goal_switch=='immediate'
    assert sim.hold_steps==(3 if args.reverse else 1)

    torch.manual_seed(args.seed+1)
    offset=(torch.rand(n,3,device=device)-.5)*.001
    sim.root_states[:,1,:3]=sim.cube_position+offset.repeat(3,1)
    ids=torch.arange(3*n,device=device,dtype=torch.int32)*2+1
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(ids),3*n)
    sim.compute_observations()
    cam=None if args.ideal else PalmCamera('/tmp/lc_gmh15/code/assets/gmh15',here/'yellow_tags_54mm.json')
    # Lane groups: PhysX pose, live PnP with last-value hold, first PnP frozen.
    # Unknown pose -> zero actuator increment until a camera fix is obtained.
    estimate=np.full((2*n,7),np.nan)
    goal=torch.zeros(2*n,4,device=device)
    goal[:,-1]=1
    axis=torch.zeros(2*n,3,device=device)
    axis[:,0]=1
    delta=axis_angle_quat(axis,np.pi/12)
    reference_q=goal.clone()
    waypoint=torch.zeros(2*n,device=device,dtype=torch.long)
    hold=torch.zeros_like(waypoint)
    targets=torch.tensor([30.,0.,-30.,0.],device=device)
    true_hits=[]
    phases=[]
    cond=torch.full((3*n,1),50.,device=device)
    first=np.full(2*n,-1)
    active=np.ones(3*n,bool)
    angles=[]
    all_valid=[]
    drops=np.zeros(3*n,bool)
    invalid=np.zeros(3*n,bool)
    records=[]
    status=np.full((args.seconds*50,2*n),-1.,dtype=np.float32)
    errors=np.full((args.seconds*50,2*n,2),np.nan,dtype=np.float32)
    last=np.full(2*n,-1)
    movie=out/'frames'
    movie.mkdir()
    for t in range(50*args.seconds):
        obs=sim.obs_buf.clone()
        true=sim.root_states[n:,1,:7].cpu().numpy().copy()
        ready_before=first>=0
        if args.ideal:
            update=active[n:].copy()
            if t%4:
                update[n:]=False
            xyzq=true[update].copy()
            ref=estimate[update,3:].copy()
            ref[np.isnan(ref).any(-1)]=[0,0,0,1]
            xyzq[(xyzq[:,3:]*ref).sum(-1)<0,3:]*=-1
            estimate[update]=xyzq
            first[update & (first<0)]=t
            last[update]=t
        elif t%4==0:
            joints=sim.dof_states[n:,sim.canonical_indices,0].cpu().numpy()
            for j in range(2*n):
                if not active[n+j] or (j>=n and first[j]>=0): continue
                image=cam.rgb(joints[j],true[j,:3],true[j,3:])
                est,found=cam.estimate(image)
                if est is not None:
                    reference=estimate[j,3:] if first[j]>=0 else np.array([0,0,0,1.])
                    if est[3:]@reference<0: est[3:]*=-1
                    estimate[j]=est
                    if first[j]<0: first[j]=t
                    last[j]=t
                records.append((t,j,int(bool(found)),int(est is not None)))
                if j==0 and t<600:
                    rgb=image.copy()
                    for tag,corners in found:
                        cv2.polylines(rgb,[corners.astype(np.int32)],True,(50,220,70),2)
                    cam.renderer.update_scene(cam.data,camera=cam.external)
                    exterior=cam.renderer.render()
                    frame=cv2.cvtColor(np.hstack([exterior,rgb]),cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(movie/f'{t:05}.jpg'),frame,[cv2.IMWRITE_JPEG_QUALITY,88])
        ready=first>=0
        status[t,ready]=(t-last[ready])*.02
        valid=ready & active[n:]
        if valid.any():
            errors[t,valid,0]=1000*np.linalg.norm(estimate[valid,:3]-true[valid,:3],axis=1)
            errors[t,valid,1]=np.degrees((Rotation.from_quat(estimate[valid,3:]).inv()*Rotation.from_quat(true[valid,3:])).magnitude())
        # Build camera actors' object and goal observations independently of PhysX goal/reached.
        safe=estimate.copy()
        safe[~ready]=[0,0,0,0,0,0,1]
        pose=torch.as_tensor(safe,device=device,dtype=torch.float32)
        q=pose[:,3:]
        if args.reverse:
            new=torch.as_tensor(~ready_before & ready,device=device)
            reference_q[new]=q[new]
            near=(geodesic_angle(q,goal)<np.deg2rad(10)) & torch.as_tensor(ready_before & ready,device=device)
            hold=torch.where(near,hold+1,0)
            advance=hold>=3
            waypoint+=advance.long()
            hold[advance]=0
            delta_cycle=axis_angle_quat(axis,torch.deg2rad(targets[waypoint%4]))
            goal=quat_multiply(delta_cycle,reference_q)
            phases.append(waypoint.cpu().numpy().copy())
        else:
            change=((~ready_before & ready) | ((t>0)&ready&(geodesic_angle(q,goal).cpu().numpy()<np.deg2rad(5))))
            if change.any():
                goal[change]=quat_multiply(delta[change],q[change])
        actual=keypoints(sim,q,pose[:,:3])
        desired=keypoints(sim,goal,sim.cube_position.expand(2*n,3))
        # Copy only proprioception and known dimensions from the simulation.
        vision=torch.cat([obs[n:,:45],q,obs[n:,49:64],(actual-sim.palm_position).flatten(1),
                          (actual-desired).flatten(1),obs[n:,-3:]],dim=1)
        assert vision.shape==obs[n:].shape
        obs[n:]=vision
        a=player.player.get_action(torch.cat([obs.clamp(-sim.clip_obs,sim.clip_obs),cond],-1),is_deterministic=True).reshape(3*n,7)
        a[n:][~ready]=0
        _,_,done,info=sim.step(a)
        failed=info['invalid'].bool()|~torch.isfinite(a).all(-1)
        drops |= active & info['drop'].bool().cpu().numpy()
        invalid |= active & failed.cpu().numpy()
        all_valid.append(active.copy())
        angles.append(np.where(active,info['rotation_toward_goal'].cpu().numpy(),0.))
        if args.reverse:
            true_hits.append(active & info['reached'].bool().cpu().numpy())
        active &= ~done.bool().cpu().numpy() & ~invalid
        if (t+1)%250==0:
            print('sim_s',(t+1)/50,'elapsed',round(time.monotonic()-start,1),'active',active.sum(),'acquired',first.tolist(),flush=True)
    if cam is not None:
        cam.renderer.close()
    np.savez_compressed(out/'trace.npz',angles=angles,active=all_valid,alive=active,drops=drops,invalid=invalid,
                        records=np.array(records),age=status,errors=errors,offset=offset.cpu().numpy(),first=first,true_hits=true_hits,vision_phase=phases)
    c=np.concatenate([np.zeros((1,3*n)),np.cumsum(angles,axis=0)],axis=0)
    turns=c[-1]/(2*np.pi)
    window=np.rad2deg((c[100:]-c[:-100]).min(0))
    tail=(c[-1]-c[-min(501,len(c))])/(2*np.pi)
    passed=active & ~invalid & (turns>=args.seconds/10) & (window>=15) & (tail>=min(1,args.seconds/10))
    result=dict(seed=args.seed,trials=n,seconds=args.seconds,camera_hz=12.5,control_hz=50,elapsed_s=time.monotonic()-start,rows=[])
    modes=['true_pose','ideal_50hz','ideal_12_5hz'] if args.ideal else ['true_pose','palm_tag','frozen_first_tag']
    for i,name in enumerate(modes):
        s=slice(i*n,(i+1)*n)
        result['rows'].append(dict(mode=name,passes=int(passed[s].sum()),drops=int(drops[s].sum()),invalid=int(invalid[s].sum()),
                                   turns=turns[s].round(3).tolist(),last10=tail[s].round(3).tolist(),min2_deg=window[s].round(2).tolist()))
    if args.reverse:
        hits=np.array(true_hits)
        increments=np.asarray(angles)
        for i,row in enumerate(result['rows']):
            counts=[]
            late=[]
            for lane in range(i*n,(i+1)*n):
                prev=0
                count=0
                last_hit=-1
                for t in np.flatnonzero(hits[:,lane]):
                    # Per-step rotation_toward_goal already uses the correct signed axis.
                    if increments[prev:t+1,lane].sum()<=0: break
                    count+=1
                    last_hit=t
                    prev=t+1
                counts.append(count)
                late.append(count>=9 and last_hit>=2500 and active[lane])
            row.pop('passes')
            for key in ('turns','last10','min2_deg'):
                row.pop(key)
            row.update(true_signed_goals=counts,one_cycle_live=int(((np.array(counts)>=5)&active[i*n:(i+1)*n]).sum()),
                       two_cycles_live=int(((np.array(counts)>=9)&active[i*n:(i+1)*n]).sum()),late_two_live=sum(map(int,late)))
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)
with torch.no_grad():
    run()
