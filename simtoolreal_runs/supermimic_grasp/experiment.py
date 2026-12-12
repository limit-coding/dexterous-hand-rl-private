"""A supported starting placement is represented only by the episode reset.
All subsequent motion, including the handoff to spin, is stepped in PhysX.
"""
from isaacgym import gymapi, gymtorch
from isaacgymenvs.tasks.gmh15_cube import GMH15Cube
from deployment.rl_player import RlPlayer
from deployment.rl_player_utils import read_cfg_omegaconf
from omegaconf import OmegaConf
import argparse
from pathlib import Path
import json
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument('mode', choices=['collect','test'])
p.add_argument('--seed', type=int, required=True)
p.add_argument('--n', type=int, required=True)
p.add_argument('--steps', type=int, default=3000)
p.add_argument('--grasps', type=Path, default=Path(__file__).with_name('recommended_grasp.json'))
p.add_argument('--spin-dir', type=Path, default=Path.home() / 'simtoolreal-gmh15-3090/stable60_v2')
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
root = args.spin_dir
config = str(next((root/'run/runs').glob('*/config.yaml')))
model = str(root/'checks/28600/model.pth')
device = 'cuda:0'
torch.manual_seed(args.seed)
cfg = read_cfg_omegaconf(config, device)
OmegaConf.set_struct(cfg, False)
cfg.task.env.update(dict(numEnvs=args.n, episodeLength=3200, goalAxis=[1,0,0], evalToleranceDegrees=5.))
env = GMH15Cube(OmegaConf.to_container(cfg.task,resolve=True), device,device,-1,True)
assert env.control == 'measured7' and env.action_mode == 'delta' and np.isclose(env.control_dt,.02)
initial = env.initial_closure
if args.mode == 'collect':
    target = (initial + (torch.rand(args.n,7,device=device)*2-1)*.22).clamp(0,1)
    target[0] = initial
else:
    definitions = json.loads(args.grasps.read_text())
    options = torch.tensor([item['closure'] for item in definitions],device=device)
    assert args.n % len(options) == 0
    target = options.repeat(args.n//len(options),1)
    # Pair the placement perturbations across grasps before the first physics step.
    torch.manual_seed(args.seed+1)
    offsets = torch.rand(args.n//len(options),3,device=device).repeat_interleave(len(options),dim=0)
    env.root_states[:,1,:3] = env.cube_position+(offsets-.5)*.001
    cube_ids=2*torch.arange(args.n,device=device,dtype=torch.int32)+1
    env.gym.set_actor_root_state_tensor_indexed(env.sim,gymtorch.unwrap_tensor(env.root_states),
                                              gymtorch.unwrap_tensor(cube_ids),args.n)
    player = RlPlayer(env.num_obs,env.num_acts,config,model,device,num_envs=args.n)

obs = env.reset()
start = env.root_states[:,1,:3].clone()
def state():
    cube = env.root_states[:,1]
    quat = cube[:,3:7] * torch.where(cube[:,6:7]<0,-1.,1.)
    return torch.cat(((cube[:,:3]-env.cube_position)*100, quat,
                      env.dof_states[:,:,0], env.motor_targets),-1)

def snapshot():
    cube = env.root_states[:,1]
    return torch.cat([env.dof_states[:,env.canonical_indices,0],cube[:,:3],cube[:,[6,3,4,5]]],-1).cpu().numpy()

def angle(a,b):
    return torch.rad2deg(2*torch.acos((a*b).sum(-1).abs().clamp(max=1)))

active = torch.ones(args.n,dtype=torch.bool,device=device)
states = [state().clone()]
mask = [active.clone()]
drift = torch.zeros(args.n,device=device)
tilt = drift.clone()
release_motion = drift.clone()
thumb_and_finger_steps = drift.clone()
frames = []
with torch.inference_mode():
    # Allow 0.4 s for rate-limited closure and initial settling, then hold 2 s.
    for t in range(120):
        action = ((target-env.motor_targets)/cfg.task.env.actionDelta).clamp(-1,1)
        obs,_,done,info = env.step(action)
        active &= ~done.bool() & ~info['invalid'].bool() & ~info['drop'].bool()
        cube = env.root_states[:,1]
        release_motion = torch.maximum(release_motion, (cube[:,:3]-start).norm(dim=-1)*1000)
        if t==19:
            anchor = cube[:,:7].clone()
        if t>=20:
            drift = torch.maximum(drift,(cube[:,:3]-anchor[:,:3]).norm(dim=-1)*1000)
            tilt = torch.maximum(tilt,angle(cube[:,3:7],anchor[:,3:7]))
            tip_loaded = env.contact_forces[:,env.tip_indices].norm(dim=-1)>.05
            thumb_and_finger_steps += tip_loaded[:,0] & tip_loaded[:,1:].any(dim=-1)
        if (t+1)%5==0:
            states.append(state().clone())
            mask.append(active.clone())
        if args.mode=='test' and t%2==0:
            frames.append(snapshot())
    if args.mode=='collect':
        np.savez_compressed(args.output, states=torch.stack(states).cpu().numpy(),
                            valid=torch.stack(mask).cpu().numpy(), target=target.cpu().numpy(),
                            initial=initial.cpu().numpy(), drift=drift.cpu().numpy(),tilt=tilt.cpu().numpy())
        print('valid',int(active.sum()),'median mm,deg',float(drift.median()),float(tilt.median()),flush=True)
    else:
        held = active & (drift<=3) & (tilt<=5) & (release_motion<=15)
        angle_sum = torch.zeros_like(drift)
        history = torch.zeros(100,args.n,device=device)
        minimum = torch.full_like(drift,float('inf'))
        mode = torch.full((args.n,1),50.,device=device)
        tail_start = torch.zeros_like(drift)
        for t in range(args.steps):
            action = player.player.get_action(torch.cat([obs['obs'],mode],-1),is_deterministic=True).reshape(args.n,7)
            hold_action = ((target-env.motor_targets)/cfg.task.env.actionDelta).clamp(-1,1)
            action = torch.where((held & active)[:,None], action, hold_action)
            obs,_,done,info = env.step(action)
            active &= ~done.bool() & ~info['invalid'].bool() & ~info['drop'].bool() & torch.isfinite(action).all(-1)
            angle_sum += torch.where(active,info['rotation_toward_goal'].nan_to_num(),0.)
            if t>=99:
                minimum = torch.minimum(minimum,angle_sum-history[t%100])
            history[t%100]=angle_sum
            if t==args.steps-501:
                tail_start=angle_sum.clone()
            if t%2==0:
                frames.append(snapshot())
            if (t+1)%500==0: print('spin seconds',(t+1)*.02,flush=True)
        turns=angle_sum/(2*np.pi)
        tail=(angle_sum-tail_start)/(2*np.pi)
        passed=held & active & (torch.rad2deg(minimum)>=15) & (turns>=6) & (tail>=1) & (args.steps==3000)
        items=[]
        for j,definition in enumerate(definitions):
            ix=slice(j,None,len(options))
            items.append(dict(name=definition['name'],tested=args.n//len(options),held=int(held[ix].sum()),
                              held_and_full_spin=int(passed[ix].sum()) if args.steps==3000 else None,survived=int(active[ix].sum()),
                              median_hold_mm=float(drift[ix].median()),median_hold_deg=float(tilt[ix].median()),
                              median_thumb_and_other_loaded_fraction=float(thumb_and_finger_steps[ix].median()/100),
                              median_settling_and_hold_mm=float(release_motion[ix].median()),
                              median_turns=float(turns[ix].median()),median_last10=float(tail[ix].median())))
        print(items,flush=True)
        lanes=np.arange(args.n)
        np.savez_compressed(args.output.with_suffix('.npz'),qpos=np.array(frames),passed=passed.cpu().numpy(),
                            held=held.cpu().numpy(),turns=turns.cpu().numpy(),group=lanes%len(options))
        args.output.write_text(json.dumps(dict(seed=args.seed,spin_seconds=args.steps*.02,results=items), indent=2))
