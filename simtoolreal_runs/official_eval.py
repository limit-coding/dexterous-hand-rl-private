"""Run upstream DexToolBench evaluation without a browser or real-time sleeps."""
from isaacgym import gymapi  # Must precede torch.
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

import dextoolbench.eval_isaacgym as upstream
from deployment.rl_player import RlPlayer


class HeadlessEvalRunner:
    def __init__(self, env, config_path, checkpoint_path, output_dir, **kwargs):
        self.env = env
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.policy = RlPlayer(
            num_observations=env.num_obs, num_actions=env.num_acts,
            config_path=str(config_path), checkpoint_path=str(checkpoint_path),
            device=env.device, num_envs=env.num_envs,
        )

    def run_eval(self, num_episodes):
        episodes = []
        trajectory = []
        for episode in range(num_episodes):
            self.policy.reset()
            obs, _, _, _ = self.env.step(
                torch.zeros((1, self.env.num_acts), device=self.env.device)
            )
            # Upstream resets its timeout counter after every achieved goal.
            limit = self.env.max_episode_length * (self.env.max_consecutive_successes + 1)
            for step in range(limit):
                if episode == 0:
                    trajectory.append({
                        "joint_pos": self.env.arm_hand_dof_pos[0].cpu().tolist(),
                        "object_pose": self.env.object_state[0, :7].cpu().tolist(),
                        "goal_pose": self.env.goal_pose[0].cpu().tolist(),
                        "successes": int(self.env.successes[0]),
                    })
                with torch.no_grad():
                    action = self.policy.get_normalized_action(obs["obs"], True)
                if not torch.isfinite(action).all():
                    raise RuntimeError("Non-finite policy action")
                obs, reward, done, info = self.env.step(action)
                if done[0]:
                    break
            else:
                raise RuntimeError("Evaluation exceeded the full upstream episode bound")
            episodes.append({
                "episode": episode, "steps": step + 1,
                "goals": int(self.env.successes[0]),
                "max_goals": self.env.max_consecutive_successes,
            })
            print("EPISODE", json.dumps(episodes[-1]), flush=True)
        result = {
            "episodes": episodes,
            "avg_goal_pct": float(np.mean([
                100 * row["goals"] / row["max_goals"] for row in episodes
            ])),
            "source": "upstream DexToolBench task and success criteria",
        }
        (self.output_dir / "eval.json").write_text(json.dumps(result, indent=2))
        (self.output_dir / "trajectory.json").write_text(json.dumps(trajectory))
        (self.output_dir / "env_config.yaml").write_text(OmegaConf.to_yaml(self.env.cfg))
        print("EVALUATION_COMPLETE", json.dumps(result), flush=True)


original_create_env = upstream.create_env


def create_headless_env(**kwargs):
    kwargs["overrides"].update({
        "task.env.enableCameraSensors": False,
        "task.env.capture_viewer": True,
        "task.env.capture_viewer_freq": 1,
        "task.env.capture_viewer_len": 600,
        "task.env.capture_viewer_once": True,
    })
    return original_create_env(**kwargs)


if __name__ == "__main__":
    upstream.create_env = create_headless_env
    upstream.EvalRunner = HeadlessEvalRunner
    upstream.main()
