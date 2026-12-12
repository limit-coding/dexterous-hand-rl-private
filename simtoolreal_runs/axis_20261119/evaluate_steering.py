"""Probe the released spinX checkpoint with mirrored commands, without training."""
from isaacgym import gymapi
import argparse
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from deployment.rl_player import RlPlayer
from deployment.rl_player_utils import read_cfg_omegaconf
from isaacgymenvs.tasks.gmh15_cube import GMH15Cube

parser = argparse.ArgumentParser()
parser.add_argument("config")
parser.add_argument("checkpoint")
parser.add_argument("output", type=Path)
parser.add_argument("--tilt-deg", type=float, default=15.0)
args = parser.parse_args()
cfg = read_cfg_omegaconf(args.config, "cuda:0")
cfg.task.env.numEnvs = 320
OmegaConf.set_struct(cfg, False)
cfg.task.env.evalToleranceDegrees = cfg.task.env.targetToleranceDegrees
seed = 20261119
torch.manual_seed(seed)
np.random.seed(seed)


class SteeringProbe(GMH15Cube):
    phase = 1

    def sample_goal(self, ids, axis=None, degrees=None):
        # Five interleaved groups. Each keeps its chosen axis until the halfway cue.
        if axis is None:
            lateral = np.tan(np.deg2rad(args.tilt_deg)) * self.phase
            commands = self.tensor([[1, 0, 0], [1, lateral, 0], [1, -lateral, 0],
                                    [1, 0, lateral], [1, 0, -lateral]])
            axis = commands[ids % 5]
        super().sample_goal(ids, axis, degrees)


env = SteeringProbe(OmegaConf.to_container(cfg.task, resolve=True), "cuda:0", "cuda:0", -1, True)
player = RlPlayer(env.num_obs, env.num_acts, args.config, args.checkpoint, "cuda:0", num_envs=env.num_envs)
torch.manual_seed(seed + 1)
obs = env.reset()
alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
drops = torch.zeros_like(alive)
q, mask, command, target = [], [], [], []
for step in range(499):
    if step == 250:
        env.phase = -1
        env.sample_goal(torch.arange(env.num_envs, device=env.device))
        env.compute_observations()
        obs["obs"] = env.obs_buf.clamp(-env.clip_obs, env.clip_obs)
    command.append(env.goal_axis.cpu().numpy().copy())
    with torch.no_grad():
        inputs = torch.cat([obs["obs"], torch.full((env.num_envs, 1), 50., device=env.device)], -1)
        act = player.player.get_action(inputs, is_deterministic=True).reshape(env.num_envs, env.num_acts)
        obs, _, done, info = env.step(act)
        assert torch.isfinite(act).all() and not (alive & info["invalid"].bool()).any()
    q.append(env.root_states[:, 1, [6, 3, 4, 5]].cpu().numpy().copy())
    target.append(env.motor_targets.cpu().numpy().copy())
    mask.append(alive.cpu().numpy().copy())
    drops |= alive & info["drop"].bool()
    alive &= ~done.bool()
np.savez_compressed(args.output, quat=q, valid=mask, command=command, target=target, drops=drops.cpu().numpy(), dt=.02)
