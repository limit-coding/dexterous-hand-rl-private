"""Independent first-episode evaluation of GMH15 SAPG checkpoints."""
from isaacgym import gymapi
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from deployment.rl_player import RlPlayer
from deployment.rl_player_utils import read_cfg_omegaconf
from isaacgymenvs.tasks.gmh15_cube import GMH15Cube

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, required=True)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--num-envs", type=int, default=128)
parser.add_argument("--seed", type=int, default=20261115)
parser.add_argument("--zero-action", action="store_true")
parser.add_argument("--replay-actions", type=Path)
parser.add_argument("--replay-lane", type=int, default=0)
parser.add_argument("--goal-shuffle", action="store_true",
                    help="Policy sees another environment's goal; success is still scored on its own")
parser.add_argument("--opposite-goals", action="store_true",
                    help="Envs i and i+N/2 get the same axis with opposite sign")
parser.add_argument("--policy-id", type=float, default=50, choices=[0, 10, 20, 30, 40, 50])
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
cfg = read_cfg_omegaconf(str(args.config), "cuda:0")
cfg.task.env.numEnvs = args.num_envs
OmegaConf.set_struct(cfg, False)
eval_tolerance = float(cfg.task.env.get("targetToleranceDegrees", 10))
cfg.task.env.evalToleranceDegrees = eval_tolerance
torch.manual_seed(args.seed)
np.random.seed(args.seed)
env = GMH15Cube(OmegaConf.to_container(cfg.task, resolve=True), "cuda:0", "cuda:0", -1, True)
policy = None
replay_actions = None
if args.replay_actions is not None:
    if args.zero_action:
        raise ValueError("Choose one action baseline")
    recorded = np.load(args.replay_actions)
    sequence = recorded["action"][:, args.replay_lane]
    if sequence.shape[0] < env.max_episode_length - 1 or sequence.shape[1] != env.num_acts:
        raise ValueError("Replay requires a complete action sequence with matching dimensions")
    replay_actions = torch.tensor(sequence, device="cuda:0")
elif not args.zero_action:
    policy = RlPlayer(env.num_obs, env.num_acts, str(args.config),
                      str(args.checkpoint), "cuda:0", num_envs=args.num_envs)
# Goal draws during evaluation remain independent of network initialization size.
torch.manual_seed(args.seed + 1)
half = args.num_envs // 2
if args.opposite_goals:
    if args.num_envs % 2:
        raise ValueError("--opposite-goals needs an even number of environments")
    axis = torch.nn.functional.normalize(torch.randn((half, 3), device="cuda:0"), dim=-1)
    env.sample_goal(torch.arange(args.num_envs, device="cuda:0"), torch.cat((axis, -axis)))
    env.compute_observations()
shuffle = torch.roll(torch.arange(args.num_envs, device="cuda:0"), 1)
toward_goal = torch.zeros(args.num_envs, device="cuda:0")
first_goal_alive = torch.ones(args.num_envs, dtype=torch.bool, device="cuda:0")
alive = torch.ones(args.num_envs, dtype=torch.bool, device="cuda:0")
drops = torch.zeros_like(alive)
invalid = torch.zeros_like(alive)
goals = torch.zeros(args.num_envs, device="cuda:0")
steps = torch.zeros_like(goals)
best_error = torch.full_like(goals, float("inf"))
trace = {key: [] for key in ("qpos", "goal", "valid", "reached", "error", "angular_speed",
                            "action", "normalized_target")}
obs = env.reset()
for step in range(env.max_episode_length):
    with torch.no_grad():
        action = torch.zeros((args.num_envs, env.num_acts), device="cuda:0")
        if replay_actions is not None:
            action = replay_actions[step].unsqueeze(0).expand(args.num_envs, -1)
        if policy is not None:
            policy_obs = obs["obs"]
            if args.goal_shuffle:
                # obs[64:88] = corners - palm, obs[88:112] = corners - goal corners.
                policy_obs = policy_obs.clone()
                other_goal = obs["obs"][shuffle, 64:88] - obs["obs"][shuffle, 88:112]
                policy_obs[:, 88:112] = obs["obs"][:, 64:88] - other_goal
            conditioned_obs = torch.cat((policy_obs, torch.full(
                (args.num_envs, 1), args.policy_id, device="cuda:0")), dim=-1)
            action = policy.player.get_action(conditioned_obs, is_deterministic=True)
            action = action.reshape(args.num_envs, env.num_acts)
        if not torch.isfinite(action).all():
            raise RuntimeError("Non-finite policy action")
        obs, reward, done, info = env.step(action)
        if not np.isclose(env.success_tolerance, np.deg2rad(eval_tolerance)):
            raise RuntimeError(f"Evaluation tolerance deviated from {eval_tolerance} degrees")
    # Signed rotation about the first goal's axis, until the first goal completes.
    toward_goal += torch.where(alive & first_goal_alive, info["rotation_toward_goal"], 0)
    first_goal_alive &= ~info["reached"].bool()
    cube = env.root_states[:, 1]
    qpos = torch.cat((env.dof_states[:, env.canonical_indices, 0], cube[:, :3], cube[:, [6, 3, 4, 5]]), -1)
    trace["qpos"].append(qpos.cpu().numpy().copy())
    trace["goal"].append(env.goal_quat[:, [3, 0, 1, 2]].cpu().numpy().copy())
    trace["valid"].append(alive.cpu().numpy().copy())
    trace["reached"].append((info["reached"].bool() & alive).cpu().numpy().copy())
    trace["error"].append(info["angle_error"].cpu().numpy().copy())
    trace["angular_speed"].append(cube[:, 10:13].norm(dim=-1).cpu().numpy().copy())
    normalized_target = (env.motor_targets if env.control == "measured7" else
                         (env.targets-env.lower)/(env.upper-env.lower))
    trace["action"].append(action.cpu().numpy().copy())
    trace["normalized_target"].append(normalized_target.cpu().numpy().copy())
    drops |= alive & info["drop"].bool()
    invalid |= alive & info["invalid"].bool()
    goals = torch.where(alive, info["successes"], goals)
    best_error = torch.where(alive, torch.minimum(best_error, info["angle_error"]), best_error)
    steps += alive
    alive &= ~done.bool()
    if not alive.any():
        break
success = (goals >= 1) & ~drops
all_actions = np.stack(trace["action"])
all_targets = np.stack(trace["normalized_target"])
all_valid = np.stack(trace["valid"])
outward = ((all_targets <= .0001) & (all_actions < -.9)) | ((all_targets >= .9999) & (all_actions > .9))
summary = {
    "seed": args.seed, "num_envs": args.num_envs, "zero_action": args.zero_action,
    "action_replay": None if args.replay_actions is None else {
        "source": str(args.replay_actions), "lane": args.replay_lane,
        "sha256": hashlib.sha256(args.replay_actions.read_bytes()).hexdigest(),
        "description": "Same recorded action sequence in every environment, independent of its goal",
    },
    "policy_id": args.policy_id,
    "control": env.control, "checkpoint": str(args.checkpoint),
    "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    "success_count": int(success.sum()), "success_rate": float(success.float().mean()),
    "three_goal_count": int(((goals >= 3) & ~drops).sum()),
    "drop_count": int(drops.sum()), "invalid_count": int(invalid.sum()),
    "clipped_action_fraction": float((np.abs(all_actions[all_valid]) >= .999).mean()),
    "outward_command_at_limit_fraction": float(outward[all_valid].mean()),
    "mode": ("opposite_goals" if args.opposite_goals else "goal_shuffle" if args.goal_shuffle
             else "zero_action" if args.zero_action else "replay" if args.replay_actions else "policy"),
    "tolerance_degrees": eval_tolerance,
    "target_degrees": float(cfg.task.env.targetDegrees),
    "first_goal_rotation_toward_goal_deg_mean": float(torch.rad2deg(toward_goal).mean()),
    "goals": goals.int().cpu().tolist(), "drops": drops.cpu().tolist(),
    "episode_steps": steps.int().cpu().tolist(),
    "best_error_degrees": torch.rad2deg(best_error).cpu().tolist(),
    "criterion": (f"Random-axis relative {cfg.task.env.targetDegrees}-degree targets. Error <{eval_tolerance} "
                  f"degrees and angular speed <1 rad/s for {env.hold_steps} consecutive control steps. "
                  "Success also requires surviving the full first episode."),
    "physics": "Isaac Gym Preview 4 PhysX, 1 ms substep, 50 Hz control",
    "control_model": "Measured unloaded seven-input closure mapped to ideal 15 position servos, or matched independent-joint ablation",
}
if args.opposite_goals:
    actions = torch.tensor(all_actions[:50])
    rotation = torch.rad2deg(toward_goal)
    summary["opposite_goals"] = {
        "description": "Same start state, goal axes +a (first half) and -a (second half)",
        "rotation_toward_goal_deg_plus_mean": float(rotation[:half].mean()),
        "rotation_toward_goal_deg_minus_mean": float(rotation[half:].mean()),
        "pair_action_difference_first_50_steps": float((actions[:, :half] - actions[:, half:]).abs().mean()),
        "action_magnitude_first_50_steps": float(actions.abs().mean()),
        "success_plus": int(success[:half].sum()), "success_minus": int(success[half:].sum()),
    }
(args.output / "summary.json").write_text(json.dumps(summary, indent=2))
(args.output / "env_config.yaml").write_text(OmegaConf.to_yaml(cfg.task))
np.savez_compressed(args.output / "trajectory.npz", **{k: np.stack(v) for k,v in trace.items()}, dt=.02)
print("EVALUATION_COMPLETE", {k:v for k,v in summary.items()
                              if k not in ("goals", "drops", "episode_steps", "best_error_degrees")}, flush=True)
