"""Stage-A task checks: fixed-action rollouts that record reward and diagnostics.

--mode zero      all-zero actions
--mode constant  constant +0.5 closure on every input (a fixed, goal-blind action)
"""
from isaacgym import gymapi  # noqa: F401  (must precede torch)
import argparse
import json
from pathlib import Path

from hydra import compose, initialize
from omegaconf import OmegaConf
import torch
import isaacgymenvs  # noqa: F401
from isaacgymenvs.tasks.gmh15_cube import GMH15Cube

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="GMH15Cube")
parser.add_argument("--mode", default="zero", choices=["zero", "constant"])
parser.add_argument("--num-envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=499)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("overrides", nargs="*")
args = parser.parse_args()
torch.manual_seed(100)
with initialize(version_base="1.1", config_path="code/isaacgymenvs/cfg"):
    cfg = compose(config_name="config", overrides=[
        f"task={args.task}", "train=SimToolRealLSTMAsymmetricPPO",
        f"task.env.numEnvs={args.num_envs}", *args.overrides])
env = GMH15Cube(OmegaConf.to_container(cfg.task, resolve=True), "cuda:0", "cuda:0", -1, True)
action = torch.zeros((args.num_envs, env.num_acts), device="cuda:0")
if args.mode == "constant":
    action += .5
rewards, reached, dropped, toward = [], 0, torch.zeros(args.num_envs, dtype=torch.bool, device="cuda:0"), 0.
cumulative = {}
alive = torch.ones_like(dropped)
for step in range(args.steps):
    obs, reward, done, info = env.step(action)
    rewards.append(reward.mean().item())
    reached += int((info["reached"].bool() & alive).sum())
    dropped |= alive & info["drop"].bool()
    toward += float(torch.rad2deg(info.get("rotation_toward_goal", torch.zeros(args.num_envs, device="cuda:0"))[alive]).sum())
    for k, v in info.get("episode_cumulative", {}).items():
        cumulative[k] = cumulative.get(k, 0.) + float(v[alive].sum())
    alive &= ~done.bool()
result = {"task": args.task, "mode": args.mode, "envs": args.num_envs, "steps": args.steps,
          "overrides": args.overrides,
          "reward_sum_per_env": sum(rewards), "goals_reached": reached,
          "drop_count": int(dropped.sum()),
          "tolerance_degrees": float(torch.rad2deg(torch.tensor(env.success_tolerance))),
          "rotation_toward_goal_deg_per_env": toward / args.num_envs,
          "cumulative_terms_per_env": {k: v / args.num_envs for k, v in cumulative.items()},
          "reward_trace_first10": rewards[:10]}
args.output.write_text(json.dumps(result, indent=2))
print("STAGE_A_CHECK", json.dumps(result), flush=True)
