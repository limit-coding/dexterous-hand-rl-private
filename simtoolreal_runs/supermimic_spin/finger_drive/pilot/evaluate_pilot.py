"""Independent paired, first-episode recordings for physical scoring."""
from isaacgym import gymapi, gymtorch
import argparse
from pathlib import Path
import sys
import time
import numpy as np
import torch
here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root))
from physics import RotEnv, EnvCfg
from nets import Actor
from deployment.rl_player import RlPlayer
p = argparse.ArgumentParser()
p.add_argument('name')
p.add_argument('seed', type=int)
p.add_argument('trials', type=int)
p.add_argument('seconds', type=int)
p.add_argument('models', nargs='+')
p.add_argument('--surface',action='store_true')
args = p.parse_args()
start = time.monotonic()
torch.manual_seed(args.seed)
n, steps = args.trials, args.seconds*50
env = RotEnv(EnvCfg(n*len(args.models), 'cuda:0', episode_steps=steps+1))
sim = env.sim
torch.manual_seed(args.seed+1)
offset = (torch.rand(n,3,device=env.dev)-.5)*.001
sim.root_states[:,1,:3] = sim.cube_position + offset.repeat(len(args.models),1)
ids = 2*torch.arange(env.N,device=env.dev,dtype=torch.int32)+1
sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(ids),env.N)
sim.compute_observations()
actors = []
for name in args.models:
    if name == 'ppo':
        base = root.parent/'stable60_v2'
        cfg = base/'run/runs/00_GMH15CubeV2_measured7_s0/config.yaml'
        actors.append(RlPlayer(sim.num_obs,sim.num_acts,str(cfg),str(base/'checks/28600/model.pth'),'cuda:0',num_envs=n))
        continue
    if name == 'base':
        path = root/'run/actor-024400.pt'
    elif name.startswith('h'):
        path = here/'surface/short'/f'pilot-{int(name[1:]):03}.pt'
    elif name.startswith('s'):
        path = here/'surface/run'/f'pilot-{int(name[1:]):03}.pt'
    elif name.startswith('p'):
        path = here/'paired_ppo01'/f'ppo-{int(name[1:]):03}.pt'
    else:
        path = here/'trial01'/f'pilot-{int(name):03}.pt'
    ck = torch.load(path,map_location=env.dev)
    actor = Actor(env.obs_dim,7,hidden=ck['hidden']).to(env.dev)
    actor.load_state_dict(ck['actor'])
    actors.append(actor.eval())
cond = torch.full((n,1),50.,device=env.dev)
pose, force, angle, failed, accel = [], [], [], [], []
# Save a short synchronized playback of the long physical test.
hand_frames = []
with torch.no_grad():
    for t in range(steps):
        obs = env.obs()
        actions = []
        for i,(name,actor) in enumerate(zip(args.models,actors)):
            sl = slice(i*n,(i+1)*n)
            if name=='ppo':
                o = sim.obs_buf[sl].clamp(-sim.clip_obs,sim.clip_obs)
                a = actor.player.get_action(torch.cat([o,cond],dim=-1),is_deterministic=True).reshape(n,7)
            else:
                a = actor(obs[sl])
            actions.append(a)
        action = torch.cat(actions)
        row = env.step(action)
        state = row['x1']
        angle.append(row['rotation'].clone())
        failed.append(row['drop'] | row['bad'] | ~torch.isfinite(action).all(-1) | row['done'])
        accel.append(((state[:,15:30]-row['x0'][:,15:30])/.02).square().mean(-1))
        pose.append(state[:,30:42].clone())
        if args.surface and args.seconds >= 60 and t < 750 and t % 2 == 1:
            hand_frames.append(state[:,:15][:,sim.canonical_indices].clone())
        force.append(sim.contact_forces[:,sim.tip_indices].norm(dim=-1))
def stack(data):
    return torch.stack(data).cpu().numpy()
out = here / ('surface/run' if args.surface else 'trial01')
if hand_frames:
    np.savez_compressed(out/f'{args.name}_hands.npz', joint=stack(hand_frames))
np.savez_compressed(out/f'{args.name}.npz', poses=stack(pose), angle=stack(angle),
                    force=stack(force), failed=stack(failed), accel2=stack(accel), models=args.models,
                    trials=n, seed=args.seed, offset=offset.cpu().numpy(), eval_s=time.monotonic()-start)
