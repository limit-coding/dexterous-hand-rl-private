"""Paired palm/finger ablations with fixed actor weights and first-episode scoring."""
from isaacgym import gymapi,gymtorch
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from physics import RotEnv,EnvCfg
from nets import Actor
from deployment.rl_player import RlPlayer

p=argparse.ArgumentParser()
p.add_argument('policy',choices=['sm','ppo'])
p.add_argument('--seed',default=711024,type=int)
p.add_argument('--trials',default=100,type=int)
p.add_argument('--palm-material',action='store_true')
args=p.parse_args()
here=Path(__file__).resolve().parent
# (name, palm disabled, fingers disabled, surface material, new-action weight)
cases=[('normal',False,False,.8,1.),('no_palm',True,False,.8,1.),
       ('no_fingers',False,True,.8,1.),('no_palm_lower_mu',True,False,.4,1.),
       ('normal_smooth',False,False,.8,.75),('no_palm_smooth',True,False,.8,.75)]
if args.palm_material:
    from palm_material import install_cube,set_palm_surface
    install_cube()
    cases=[('split_control',False,False,.8,1.),('zero_palm_mu',False,False,0.,1.),('zero_palm_mu_smooth',False,False,0.,.75)]
width=len(cases)
n=args.trials*width
device='cuda:0'
torch.manual_seed(args.seed)
env=RotEnv(EnvCfg(n,device,episode_steps=3000))
sim=env.sim
g=sim.gym
palm_bit=1<<20
for i,handle in enumerate(sim.envs):
    name,no_palm,no_fingers,mu,_=cases[i%width]
    if args.palm_material:
        set_palm_surface(sim,i,mu)
        continue
    names=g.get_actor_rigid_body_names(handle,0)
    ranges=g.get_actor_rigid_body_shape_indices(handle,0)
    hand=g.get_actor_rigid_shape_properties(handle,0)
    cube=g.get_actor_rigid_shape_properties(handle,1)
    assert len(cube)==1 and 'right_palm_link' in names
    blocked=set()
    for link,span in zip(names,ranges):
        is_palm=(link=='right_palm_link')
        assert is_palm or link.startswith(('right_thumb','right_index','right_middle','right_ring','right_pinky'))
        for j in range(span.start,span.start+span.count):
            assert not hand[j].filter & palm_bit
            if (is_palm and no_palm) or (not is_palm and no_fingers):
                blocked.add(j)
            hand[j].friction=mu
    # Do not add one shared bit to all finger shapes (that would change finger-finger collisions).
    # Each existing body gets its own spare bit. The cube carries all designated bits.
    if no_fingers or no_palm:
        assert len(names)<=16
        for idx,(link,span) in enumerate(zip(names,ranges)):
            if span.start not in blocked or not span.count: continue
            bit=1<<(15+idx)
            assert all(not prop.filter & bit for prop in hand)
            for j in range(span.start,span.start+span.count):
                hand[j].filter |=bit
            cube[0].filter |=bit
    cube[0].friction=mu
    g.set_actor_rigid_shape_properties(handle,0,hand)
    g.set_actor_rigid_shape_properties(handle,1,cube)
    a=g.get_actor_rigid_shape_properties(handle,0)
    b=g.get_actor_rigid_shape_properties(handle,1)[0]
    assert {j for j,h in enumerate(a) if h.filter & b.filter}==blocked
    assert abs(b.friction-mu)<1.e-5 and all(abs(h.friction-mu)<1.e-5 for h in a)
    if i<width: print(name,'blocked shapes',len(blocked),'of',len(a),flush=True)
# Identical placement in all conditions and across policies, before first physics step.
torch.manual_seed(args.seed+1)
offset=(torch.rand(args.trials,3,device=device)-.5)*.001
sim.root_states[:,1,:3]=sim.cube_position+offset.repeat_interleave(width,dim=0)
cube_ids=2*torch.arange(n,device=device,dtype=torch.int32)+1
g.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(cube_ids),n)
sim.compute_observations()
if args.policy=='sm':
    ck=torch.load(str(here.parent/'run/actor-024400.pt'),map_location=device)
    actor=Actor(env.obs_dim,7,hidden=ck['hidden']).to(device)
    actor.load_state_dict(ck['actor']);actor.eval()
else:
    base=Path.home()/'simtoolreal-gmh15-3090/stable60_v2'
    cfg=str(base/'run/runs/00_GMH15CubeV2_measured7_s0/config.yaml')
    player=RlPlayer(sim.num_obs,sim.num_acts,cfg,str(base/'checks/28600/model.pth'),device,num_envs=n)
    condition=torch.full((n,1),50.,device=device)
alpha=torch.tensor([case[-1] for case in cases],device=device).repeat(args.trials)[:,None]
prev=torch.zeros(n,7,device=device)
angles=[]
poses=[]
active=torch.ones(n,device=device,dtype=torch.bool)
dropped=torch.zeros_like(active)
invalid=torch.zeros_like(active)
command_change=torch.zeros(n,device=device)
joint_accel=torch.zeros_like(command_change)
with torch.no_grad():
    for t in range(3000):
        raw=actor(env.obs()) if args.policy=='sm' else player.player.get_action(torch.cat((sim.obs_buf.clamp(-sim.clip_obs,sim.clip_obs),condition),-1),is_deterministic=True).reshape(n,7)
        action=alpha*raw+(1-alpha)*prev
        row=env.step(action)
        dropped|=active & row['drop']
        invalid|=active & (row['bad'] | ~torch.isfinite(action).all(-1))
        angles.append(torch.where(active,row['rotation'].nan_to_num(),0.))
        if t>=100:
            command_change+=(action-prev).square().mean(-1)
            joint_accel+=((row['x1'][:,15:30]-row['x0'][:,15:30])/.02).square().mean(-1)
        prev=action
        if t%2==1:
            x=row['x1']
            poses.append(torch.cat((x[:,:15][:,sim.canonical_indices],x[:,30:42]),dim=1))
        if t<2999:active &= ~row['done']
        if (t+1)%500==0:print('sim seconds',(t+1)/50,flush=True)
a=torch.stack(angles)
c=torch.cat((torch.zeros_like(a[:1]),a)).cumsum(0)
turns=c[-1]/(2*np.pi);tail=(c[-1]-c[-501])/(2*np.pi)
alive=active & ~invalid & ~dropped
passed=alive & (turns>=6) & (tail>=1) & (torch.rad2deg(c[100:]-c[:-100]).amin(0)>=15)
rms=(joint_accel/2900).sqrt()
delta=(command_change/2900).sqrt()
rows=[]
for j,case in enumerate(cases):
    ids=torch.arange(j,n,width,device=device)
    success=ids[passed[ids]]
    def med(x, lanes):
        return float(np.median(x[lanes].cpu().numpy())) if len(lanes) else None
    rows.append(dict(case=case[0],passed=int(len(success)),drops=int(dropped[ids].sum()),invalid=int(invalid[ids].sum()),
                     turns=med(turns,ids),tail=med(tail,ids),joint_accel_rms_success=med(rms,success),
                     command_delta_rms_success=med(delta,success)))
tag='material' if args.palm_material else 'contact'
out=here/f'{args.policy}_{tag}_{args.seed}'
np.savez_compressed(out.with_suffix('.npz'),poses=torch.stack(poses).cpu().numpy(),angle=c[2::2].cpu().numpy(),
                    passed=passed.cpu().numpy(),turns=turns.cpu().numpy(),rms=rms.cpu().numpy(),delta=delta.cpu().numpy(),offset=offset.cpu().numpy())
result=dict(policy=args.policy,seed=args.seed,trials=args.trials,cases=cases,rows=rows)
out.with_suffix('.json').write_text(json.dumps(result,indent=2))
print(rows,flush=True)
