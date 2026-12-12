"""Score the first 60-second episode in each lane, using actual world-frame rotation."""
import argparse
import json
from pathlib import Path
import numpy as np
from axis_task import EpisodeAxis, world_increment
import torch
from deployment.rl_player import RlPlayer
from deployment.rl_player_utils import read_cfg_omegaconf
from omegaconf import OmegaConf


def angle_error(vector, command):
    dot = np.sum(vector * command, axis=-1)
    cross = np.linalg.norm(np.cross(vector, command), axis=-1)
    return np.where(np.linalg.norm(vector, axis=-1) > 1e-7, np.degrees(np.arctan2(cross, dot)), 180.)


def evaluate(args):
    n = args.trials * len(args.angles)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = read_cfg_omegaconf(str(args.config), 'cuda:0')
    OmegaConf.set_struct(cfg, False)
    cfg.task.env.update(dict(numEnvs=n, episodeLength=3001, trialAngles=args.angles,
                             encodeAngle=not args.parent, evalToleranceDegrees=5.))
    env = EpisodeAxis(OmegaConf.to_container(cfg.task, resolve=True), 'cuda:0', 'cuda:0', -1, True)
    policy = RlPlayer(env.num_obs, env.num_acts, str(args.config), str(args.model), 'cuda:0', num_envs=n)
    torch.manual_seed(args.seed+1)
    obs = env.reset()
    expected = torch.deg2rad(env.tensor(args.angles).repeat(args.trials))
    command = torch.stack((expected.cos(), expected.sin(), torch.zeros_like(expected)), dim=1)
    mode = torch.full((n, 1), 50., device=env.device)
    live = torch.ones(n, dtype=torch.bool, device=env.device)
    drops = torch.zeros_like(live)
    invalid = torch.zeros_like(live)
    increments = []
    with torch.inference_mode():
        for step in range(3000):
            assert torch.allclose(env.goal_axis, command, atol=1e-6)
            prev = env.prev_cube_quat.clone()
            action = policy.player.get_action(torch.cat((obs['obs'], mode), -1), is_deterministic=True).reshape(n, 7)
            obs, _, done, info = env.step(action)
            inc = world_increment(prev, env.prev_cube_quat)
            bad = info['invalid'].bool() | ~torch.isfinite(inc).all(1) | ~torch.isfinite(action).all(1)
            increments.append(torch.where(live[:, None], inc.nan_to_num(), 0.).cpu().numpy())
            invalid |= live & bad
            drops |= live & info['drop'].bool()
            if step < 2999:
                live &= ~done.bool()
            if (step+1) % 500 == 0:
                print('sim_seconds', (step+1)/50, flush=True)
    axis = command.cpu().numpy()
    rot = np.array(increments, dtype=np.float64)
    prefix = np.concatenate((np.zeros((1,n)), (rot*axis).sum(2).cumsum(0)))
    total = prefix[-1] / (2*np.pi)
    tail = (prefix[-1]-prefix[-501]) / (2*np.pi)
    min_2s = np.degrees((prefix[100:]-prefix[:-100]).min(0))
    survived = (live & ~drops & ~invalid).cpu().numpy()
    spin = survived & (total >= 6) & (tail >= 1) & (min_2s >= 15)
    summed = rot.sum(0)
    error = angle_error(summed, axis)
    blocks = angle_error(rot.reshape(6,500,n,3).sum(1), axis)
    # Keep adjacent tested directions distinguishable, including the half-angle probe.
    spacing = min(np.diff(sorted(set(args.angles) | {0.})), default=5.)
    full_limit = min(2.5, spacing / 2)
    block_limit = min(4., spacing * .8)
    passed = spin & (error <= full_limit) & ((blocks <= block_limit).sum(0) >= 4)
    azimuth = np.degrees(np.arctan2(summed[:,1],summed[:,0]))
    rows = []
    for i, deg in enumerate(args.angles):
        group = np.arange(n) % len(args.angles) == i
        complete = group & survived
        rows.append(dict(command_deg=deg, trials=int(group.sum()), spin60=int(spin[group].sum()),
                         passed=int(passed[group].sum()), drops=int(drops.cpu().numpy()[group].sum()),
                         invalid=int(invalid.cpu().numpy()[group].sum()),
                         median_yaw_survivors=float(np.median(azimuth[complete])) if complete.any() else None,
                         median_axis_error_survivors=float(np.median(error[complete])) if complete.any() else None))
    np.savez_compressed(args.output.with_suffix('.npz'), rot=rot.astype('f4'), axis=axis,
                        survived=survived, spin60=spin, passed=passed, total=total, tail=tail,
                        min_2s=min_2s, block_error=blocks, axis_error=error)
    tmp = args.output.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(checkpoint=str(args.model), seed=args.seed, rows=rows,
                                   full_limit_deg=full_limit, block_limit_deg=block_limit), indent=2))
    tmp.replace(args.output)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('config', type=Path)
    p.add_argument('model', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--parent', action='store_true')
    p.add_argument('--angles', type=float, nargs='+', default=[-5., 0., 5.])
    p.add_argument('--trials', type=int, default=100)
    p.add_argument('--seed', type=int, required=True)
    evaluate(p.parse_args())
