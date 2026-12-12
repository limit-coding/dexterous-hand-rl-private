"""Test camera-oriented initial placement and bounded symmetric motion in live PhysX."""
from isaacgym import gymapi,gymtorch
from pathlib import Path
import sys,json,time
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'adapt'))
from shared import visual_obs,actor,RotEnv,EnvCfg,RlPlayer
from camera import PalmCamera

@torch.no_grad()
def run():
    cv2.setNumThreads(1)
    guard_test="--sightlines" in sys.argv
    seed=612439 if guard_test else 903517
    n=4
    cases=[('wide',30,0,False),('narrow',15,0,False),('tilted',15,12,False),('recover',15,12,True)]
    if guard_test:
        cases=[('narrow',15,0,False),('sightlines',15,0,False)]
    total=n*len(cases)
    dev='cuda:0'
    torch.manual_seed(seed)
    sim=RotEnv(EnvCfg(total,dev,episode_steps=505)).sim
    ck=here.parents[1]/'gmh15_sequence/symmetric30/training_loop/checkpoints/45000'
    player=RlPlayer(sim.num_obs,sim.num_acts,str(ck/'config.yaml'),str(ck/'model.pth'),dev,num_envs=total).player
    cam=PalmCamera('/tmp/lc_gmh15/code/assets/gmh15',here.parent/'yellow_tags_54mm.json')
    if guard_test:
        from sightline import Sightlines
        guard=Sightlines(cam)
        override={}
    torch.manual_seed(seed+1)
    offset=(torch.rand(n,3,device=dev)-.5)*.001
    root=sim.root_states[:,1]
    root[:,:3]=sim.cube_position+offset.repeat(len(cases),1)
    amp=np.repeat([c[1] for c in cases],n)
    initial=R.from_euler('y',np.repeat([c[2] for c in cases],n),degrees=True).as_quat()
    root[:,3:7]=torch.as_tensor(initial,device=dev,dtype=torch.float32)
    ids=2*torch.arange(total,device=dev,dtype=torch.int32)+1
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(ids),total)
    sim.prev_cube_quat[:]=root[:,3:7]
    sim.compute_observations()
    # Vision estimates and commands use no object truth. Truth is reserved for rendering and scoring.
    current=np.tile([0.,0,0,0,0,0,1],(total,1))
    reference=current[:,3:].copy()
    last=np.full(total,-1);vel=np.zeros((total,3));omega=np.zeros_like(vel)
    last_targets=sim.motor_targets.clone()
    visual_phase=np.zeros(total,int); true_phase=visual_phase.copy()
    hold=np.zeros(total,int)
    cmds=np.array([1.,0.,-1.,0.])
    active=np.ones(total,bool); drop=np.zeros(total,bool)
    samples=[];errors=[];twists=[];phases=[];active_log=[]
    out=here/('sightline_test' if guard_test else 'pilot');out.mkdir(exist_ok=False);(out/'frames').mkdir()
    t0=time.monotonic()
    for t in range(500):
        true=sim.root_states[:,1,:7].cpu().numpy().copy()
        fresh=np.zeros(total,bool)
        triptych={}
        if t%4==0:
            joints=sim.dof_states[:,sim.canonical_indices,0].cpu().numpy()
            for j in np.flatnonzero(active):
                rgb=cam.rgb(joints[j],true[j,:3],true[j,3:])
                fix,found=cam.estimate(rgb)
                margin=0.
                if found:
                    margin=max(min(k[:,0].min(),639-k[:,0].max(),k[:,1].min(),479-k[:,1].max()) for _,k in found)
                if fix is not None:
                    if fix[3:]@current[j,3:]<0:fix[3:]*=-1
                    dt=(t-last[j])*.02
                    if last[j]>=0 and dt<=.24:
                        vel[j]=np.clip((fix[:3]-current[j,:3])/dt,-.12,.12)
                        w=(R.from_quat(fix[3:])*R.from_quat(current[j,3:]).inv()).as_rotvec()/dt
                        omega[j]=w*min(1,6/max(1e-8,np.linalg.norm(w)))
                    else:
                        vel[j]=0;omega[j]=0
                    if last[j]<0:reference[j]=fix[3:]
                    # Store one last clearly observed hand command for bounded recovery.
                    if last[j]<0 or margin>=15:last_targets[j]=sim.motor_targets[j]
                    fresh[j]=True;last[j]=t;current[j]=fix
                samples.append((t,int(j),int(fresh[j]),float(margin)))
                if j%n==0:
                    view=rgb.copy()
                    for _,k in found:cv2.polylines(view,[k.astype(np.int32)],True,(50,225,70),2)
                    cam.renderer.update_scene(cam.data,camera=cam.external)
                    triptych[j//n]=np.vstack((cv2.resize(cam.renderer.render(),(300,225)),cv2.resize(view,(300,225))))
            blank=np.zeros((450,300,3),dtype=np.uint8)
            frame=np.hstack([triptych.get(i,blank) for i in range(len(cases))])
            cv2.imwrite(str(out/'frames'/f'{t:04}.jpg'),cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
        ready=last>=0
        age=(t-last)*.02
        h=np.minimum(age,.12)*ready
        p=current.copy()
        p[:,:3]+=h[:,None]*vel
        est=R.from_rotvec(h[:,None]*omega)*R.from_quat(current[:,3:])
        p[:,3:]=est.as_quat()
        p[:,3:]*=np.where((p[:,3:]*current[:,3:]).sum(1)<0,-1,1)[:,None]
        rref=R.from_quat(reference)
        def goals(phase,ref):
            return R.from_euler('x',amp*cmds[phase%4],degrees=True)*ref
        err=(goals(visual_phase,rref).inv()*est).magnitude()
        visual_phase+=fresh & (np.degrees(err)<5)
        g=goals(visual_phase,rref).as_quat()
        obs=visual_obs(sim,sim.obs_buf,torch.tensor(p,dtype=torch.float32,device=dev),torch.tensor(g,dtype=torch.float32,device=dev))
        a=actor(player,obs)
        a[~ready]=0
        recovery=np.repeat([case[-1] for case in cases],n)&ready&(age>.24)
        if recovery.any():a[recovery]=((last_targets[recovery]-sim.motor_targets[recovery])/.025).clamp(-.25,.25)
        if guard_test:
            # Four-tick command lookahead, with only the obstructing finger modified.
            if t%4==0:
                override={}
                options=a[:,None,:].repeat(1,11,1)
                for finger in range(5):
                    channels=slice(finger,finger+1) if finger<4 else slice(4,7)
                    options[:,1+2*finger,channels]=0
                    options[:,2+2*finger,channels]=-.3
                targets=(sim.motor_targets[:,None,:]+.1*options).clamp(0,1)
                near=sim.closure_to_joints(targets.reshape(-1,7))[:,sim.canonical_indices].reshape(total,11,15).cpu().numpy()
                for j in range(n,total):
                    if active[j] and fresh[j]:
                        choice=guard.choose(p[j],near[j,0],near[j,1:])
                        if choice is not None:override[j]=choice
            for j,(finger,opt) in override.items():
                channels=slice(finger,finger+1) if finger<4 else slice(4,7)
                a[j,channels]=0 if opt==0 else -.3
        _,_,done,info=sim.step(a)
        actual=R.from_quat(sim.root_states[:,1,3:7].cpu().numpy())
        diff=(goals(true_phase,R.from_quat(initial)).inv()*actual).magnitude()
        hold=np.where(active & (np.degrees(diff)<5),hold+1,0)
        hit=hold>=3;true_phase+=hit;hold[hit]=0
        twist=(actual*R.from_quat(initial).inv()).as_quat()
        twists.append((np.degrees(2*np.arctan2(twist[:,0],twist[:,3]))+180)%360-180)
        errors.append(np.degrees((est.inv()*R.from_quat(true[:,3:])).magnitude()))
        phases.append(visual_phase.copy());active_log.append(active.copy())
        drop |= active & info['drop'].bool().cpu().numpy()
        active &= ~(done.bool() | info['invalid'].bool()).cpu().numpy()
        if (t+1)%100==0:print('seconds',(t+1)/50,'true waypoints',true_phase.tolist(),flush=True)
    cam.renderer.close()
    rec=np.array(samples);rows=[]
    for i,case in enumerate(cases):
        s=slice(i*n,(i+1)*n)
        rr=rec[(rec[:,1]>=i*n)&(rec[:,1]<(i+1)*n)]
        gaps=[]
        for j in range(i*n,(i+1)*n):
            hits=np.flatnonzero(rr[rr[:,1]==j,2])
            gaps.append(int(np.diff(np.r_[-1,hits,(rr[:,1]==j).sum()]).max()-1)*.08)
        rows.append(dict(name=case[0],fix_fraction=float(rr[:,2].mean()),max_gap_s=gaps,
                         fixes_clear_margin=float(((rr[:,2]>0)&(rr[:,3]>=15)).mean()),
                         true_hits=true_phase[s].tolist(),first_cycle_survived=int(((true_phase[s]>=5)&active[s]).sum()),
                         drops=int(drop[s].sum()),seen_from_start=rec[(rec[:,0]==0)&(rec[:,1]>=i*n)&(rec[:,1]<(i+1)*n),2].tolist()))
    (out/'result.json').write_text(json.dumps(dict(seed=seed,n=n,seconds=10,rows=rows,elapsed_s=time.monotonic()-t0,
                predicted_obstructions=guard.blocks if guard_test else None,
                adjusted_commands=guard.changes if guard_test else None),indent=2))
    np.savez_compressed(out/'trace.npz',samples=rec,twists=twists,phase=phases,errors=errors,active=active_log)
    print(rows,flush=True)
run()
