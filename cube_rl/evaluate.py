"""Evaluate first uninterrupted episodes and preserve all sampled lanes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .env import CubeEnv, EnvConfig
from .train import Policy


def evaluate(checkpoint_path, output, count=128, backend="warp", timestep=None,
             target_degrees=None, zero_action=False, seed=20261114):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]["env"].copy()
    config.update(num_envs=count, backend=backend, seed=seed)
    config["scene"] = config["scene"].copy()
    if backend == "cpu":
        config["device"] = "cpu"
    if timestep is not None:
        config["scene"]["timestep"] = timestep
    if target_degrees is not None:
        config["target_degrees"] = target_degrees
    env = CubeEnv(EnvConfig(**config))
    policy = Policy(env.obs_dim, env.action_dim).to(env.device)
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()
    active = torch.ones(count, dtype=torch.bool, device=env.device)
    drops = torch.zeros(count, dtype=torch.bool, device=env.device)
    invalid = torch.zeros_like(drops)
    goals = torch.zeros(count, dtype=torch.long, device=env.device)
    errors = torch.zeros(count, device=env.device)
    lengths = torch.zeros_like(goals)
    qpos, valid, targets, controls = [], [], [], []
    observation = env.observe()
    with torch.no_grad():
        for _ in range(round(config["episode_seconds"] / config["control_dt"])):
            qpos.append(env.sim.qpos.cpu().numpy().copy())
            valid.append(active.cpu().numpy().copy())
            targets.append(env.goal.cpu().numpy().copy())
            controls.append(env.sim.ctrl.cpu().numpy().copy())
            action = torch.zeros(count, env.action_dim, device=env.device) if zero_action else policy.actor(observation)
            observation, reward, done, info = env.step(action)
            goals[active] = info["goals"][active]
            errors[active] = info["error"][active]
            lengths[active] = info["age"][active]
            drops |= active & info["drop"]
            invalid |= active & info["invalid"]
            active &= ~done
    output.mkdir(parents=True, exist_ok=False)
    summary = {"checkpoint": str(checkpoint_path), "checkpoint_steps": checkpoint["steps"],
               "config": config, "zero_action": zero_action, "episodes": count,
               "goals_per_episode": goals.float().mean().item(),
               "at_least_one_goal_and_survived": ((goals >= 1) & ~drops).float().mean().item(),
               "at_least_three_goals_and_survived": ((goals >= 3) & ~drops).float().mean().item(),
               "drop_rate": drops.float().mean().item(), "invalid_episodes": invalid.sum().item(),
               "final_error_degrees_mean": errors.mean().item() * 180 / np.pi,
               "goals": goals.cpu().tolist(), "drops": drops.cpu().tolist(),
               "lengths": lengths.cpu().tolist()}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    np.savez_compressed(output / "trajectory.npz", qpos=qpos, valid=valid,
                        goal=targets, ctrl=controls, dt=config["control_dt"])
    print(json.dumps({k: v for k, v in summary.items() if k not in ("config", "goals", "drops", "lengths")}), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--backend", choices=("cpu", "warp"), default="warp")
    parser.add_argument("--timestep", type=float)
    parser.add_argument("--target-degrees", type=float)
    parser.add_argument("--zero-action", action="store_true")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.output, args.count, args.backend, args.timestep,
             args.target_degrees, args.zero_action)


if __name__ == "__main__":
    main()
