"""First-episode evaluation of GMH15CubeSpin checkpoints (continuous rotation about one axis).

Per env, until its first episode ends: signed cube rotation about the spin axis
(from adjacent quaternions, the same quantity the reward uses), whether and when
the cube was dropped, and total rotation travelled.
"""
from isaacgym import gymapi  # noqa: F401  (must precede torch)
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from deployment.rl_player import RlPlayer
from deployment.rl_player_utils import read_cfg_omegaconf
from isaacgymenvs.tasks.gmh15_cube import GMH15Cube
from isaacgymenvs.tasks.gmh15_cube_terms import geodesic_angle

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, required=True)
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--num-envs", type=int, default=256)
parser.add_argument("--seed", type=int, default=20261115)
parser.add_argument("--zero-action", action="store_true")
parser.add_argument("--trace", type=Path, help="save qpos (T, N, 22) for gmh15_render.py")
parser.add_argument("--policy-id", type=float, default=50, choices=[0, 10, 20, 30, 40, 50])
args = parser.parse_args()
if args.checkpoint is None and not args.zero_action:
    raise ValueError("Need --checkpoint or --zero-action")
cfg = read_cfg_omegaconf(str(args.config), "cuda:0")
OmegaConf.set_struct(cfg, False)
cfg.task.env.numEnvs = args.num_envs
torch.manual_seed(args.seed)
np.random.seed(args.seed)
env = GMH15Cube(OmegaConf.to_container(cfg.task, resolve=True), "cuda:0", "cuda:0", -1, True)
policy = None if args.zero_action else RlPlayer(env.num_obs, env.num_acts, str(args.config),
                                                str(args.checkpoint), "cuda:0", num_envs=args.num_envs)
n, dev = args.num_envs, "cuda:0"
alive = torch.ones(n, dtype=torch.bool, device=dev)
dropped = torch.zeros_like(alive)
survived_steps = torch.zeros(n, device=dev)
net = torch.zeros(n, device=dev)
traveled = torch.zeros(n, device=dev)
action_abs = []
qtrace = []
obs = env.reset()
start_pos = env.root_states[:, 1, :3].clone()
max_pos_dev = torch.zeros(n, device=dev)
for step in range(env.max_episode_length):
    with torch.no_grad():
        action = torch.zeros((n, env.num_acts), device=dev)
        if policy is not None:
            o = torch.cat((obs["obs"], torch.full((n, 1), args.policy_id, device=dev)), -1)
            action = policy.player.get_action(o, is_deterministic=True).reshape(n, env.num_acts)
        q_prev = env.root_states[:, 1, 3:7].clone()
        obs, reward, done, info = env.step(action)
    if args.trace is not None:
        cube = env.root_states[:, 1]
        qtrace.append(torch.cat((env.dof_states[:, env.canonical_indices, 0], cube[:, :3],
                                 cube[:, [6, 3, 4, 5]]), -1).cpu().numpy())
    inc = info["rotation_toward_goal"].nan_to_num()
    net += torch.where(alive, inc, 0)
    # After an auto-reset the cube pose jumps; done marks that step, so it is excluded via alive.
    traveled += torch.where(alive & ~done.bool(), geodesic_angle(env.root_states[:, 1, 3:7], q_prev), 0)
    max_pos_dev = torch.where(alive, torch.maximum(
        max_pos_dev, (env.root_states[:, 1, :3] - start_pos).norm(dim=-1)), max_pos_dev)
    dropped |= alive & info["drop"].bool()
    survived_steps += alive.float()
    action_abs.append(float(action[alive].abs().mean()) if alive.any() else 0.)
    alive &= ~done.bool()
dt = env.control_dt
seconds = survived_steps * dt
net_deg = torch.rad2deg(net)
summary = {
    "checkpoint": str(args.checkpoint), "zero_action": args.zero_action, "num_envs": n,
    "episode_seconds": env.max_episode_length * dt, "spin_axis": env.spin_axis.tolist(),
    "drop_count": int(dropped.sum()),
    "survived_seconds_mean": float(seconds.mean()),
    "survived_seconds_median": float(seconds.median()),
    "net_rotation_deg_mean": float(net_deg.mean()),
    "net_rotation_deg_median": float(net_deg.median()),
    "net_rotation_deg_no_drop_mean": float(net_deg[~dropped].mean()) if (~dropped).any() else None,
    "rotation_rate_deg_per_s_mean": float((net_deg / seconds.clamp_min(dt)).mean()),
    "seconds_per_turn_median": float(360 / max(float((net_deg / seconds.clamp_min(dt)).median()), 1e-9)),
    "fraction_at_least_one_turn": float((net_deg >= 360).float().mean()),
    "fraction_positive": float((net_deg > 0).float().mean()),
    "traveled_to_net_ratio_median": float((torch.rad2deg(traveled) / net_deg.abs().clamp_min(1)).median()),
    "max_position_deviation_mm_median": float(max_pos_dev.median() * 1000),
    "action_abs_mean": float(np.mean(action_abs)),
}
if args.trace is not None:
    np.savez(args.trace, qpos=np.stack(qtrace), net_rotation_deg=net_deg.cpu().numpy(),
             dropped=dropped.cpu().numpy(), dt=dt)
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(summary, indent=2))
print("SPIN_EVAL", json.dumps(summary), flush=True)
