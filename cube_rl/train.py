"""PPO with frozen rollout log probabilities and terminal-state bootstrapping."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import time

import mujoco
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .env import CubeEnv, EnvConfig


class Policy(nn.Module):
    def __init__(self, obs_dim, action_dim, *, actor_obs_dim=None, aero_style=False):
        super().__init__()
        self.actor_obs_dim = actor_obs_dim or obs_dim
        self.aero_style = aero_style
        if aero_style:
            self.actor = nn.Sequential(nn.Linear(self.actor_obs_dim, 512), nn.SiLU(),
                                       nn.Linear(512, 256), nn.SiLU(), nn.Linear(256, 128),
                                       nn.SiLU(), nn.Linear(128, action_dim))
            self.critic = nn.Sequential(nn.Linear(obs_dim, 512), nn.SiLU(), nn.Linear(512, 256),
                                        nn.SiLU(), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1))
        else:
            self.actor = nn.Sequential(nn.Linear(self.actor_obs_dim, 256), nn.ELU(), nn.Linear(256, 128),
                                       nn.ELU(), nn.Linear(128, action_dim))
            self.critic = nn.Sequential(nn.Linear(obs_dim, 256), nn.ELU(), nn.Linear(256, 128),
                                        nn.ELU(), nn.Linear(128, 1))
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)

    def distribution(self, observation):
        return Normal(self.actor(observation[..., :self.actor_obs_dim]), self.log_std.clamp(-3, 1).exp())

    def command(self, latent_action):
        return latent_action.tanh() if self.aero_style else latent_action

    def value(self, observation):
        return self.critic(observation).squeeze(-1)


def save_checkpoint(path, policy, optimizer, config, iteration, steps):
    temporary = path.with_suffix(".tmp")
    torch.save({"policy": policy.state_dict(), "optimizer": optimizer.state_dict(),
                "config": config, "iteration": iteration, "steps": steps,
                "obs_dim": policy.critic[0].in_features,
                "actor_obs_dim": policy.actor_obs_dim,
                "action_dim": len(policy.log_std)}, temporary)
    temporary.replace(path)


def train(config, output, *, init_from=None):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    seed = config["env"].get("seed", 0)
    torch.manual_seed(seed)
    np.random.seed(seed)
    spin = config.get("task") == "spin"
    if spin:
        from .spin import SpinConfig, SpinEnv
        env = SpinEnv(SpinConfig(**config["env"]))
    else:
        env = CubeEnv(EnvConfig(**config["env"]))
    config["env"] = asdict(env.config)
    policy = Policy(env.obs_dim, env.action_dim, actor_obs_dim=getattr(env, "actor_obs_dim", None),
                    aero_style=spin).to(env.device)
    if init_from is not None:
        saved = torch.load(init_from, map_location="cpu", weights_only=True)
        if saved["config"].get("task") != config.get("task"):
            raise ValueError("The initial checkpoint belongs to a different task")
        if spin and not np.allclose(saved["config"]["env"]["spin_axis"], env.config.spin_axis):
            raise ValueError("The initial checkpoint uses a different rotation axis")
        policy.load_state_dict(saved["policy"])
        config["initialized_from"] = {
            "checkpoint": str(init_from), "sha256": hashlib.sha256(init_from.read_bytes()).hexdigest(),
            "steps": saved["steps"], "iteration": saved["iteration"],
        }
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.get("learning_rate", 3e-4), eps=1e-5)
    (output / "config.json").write_text(json.dumps(config, indent=2))
    sources = {str(path.relative_to(Path(__file__).parents[1])): hashlib.sha256(path.read_bytes()).hexdigest()
               for path in Path(__file__).parent.glob("*.py")}
    metadata = {"python": platform.python_version(), "torch": torch.__version__,
                "mujoco": mujoco.__version__, "sources": sources,
                "gpu": torch.cuda.get_device_name(env.device) if env.device.type == "cuda" else None}
    (output / "provenance.json").write_text(json.dumps(metadata, indent=2))
    mujoco.mj_saveModel(env.model, str(output / "scene.mjb"))
    save_checkpoint(output / "initial.pt", policy, optimizer, config, 0, 0)
    horizon = config.get("horizon", 32)
    gamma, lam = config.get("gamma", 0.99), config.get("gae_lambda", 0.95)
    entropy_cost = config.get("entropy_cost", 0.005)
    steps = 0
    observation = env.observe()
    started = time.monotonic()
    log = (output / "metrics.jsonl").open("w")
    recent = []
    for iteration in range(1, config["iterations"] + 1):
        observations, actions, logprobs, values = [], [], [], []
        rewards, dones, next_values = [], [], []
        with torch.no_grad():
            for _ in range(horizon):
                dist = policy.distribution(observation)
                action = dist.sample()
                observations.append(observation)
                actions.append(action)
                logprobs.append(dist.log_prob(action).sum(-1))
                values.append(policy.value(observation))
                observation, reward, done, info = env.step(policy.command(action))
                if info["invalid"].any():
                    raise FloatingPointError("Nonfinite simulation state")
                next_value = policy.value(info["terminal_observation"])
                next_values.append(torch.where(info["drop"], 0.0, next_value))
                rewards.append(reward)
                dones.append(done)
                ids = done.nonzero(as_tuple=True)[0]
                recent.extend(zip(info["return"][ids].tolist(), info["goals"][ids].tolist(),
                                  info["drop"][ids].tolist()))
                recent = recent[-2048:]
            reward = torch.stack(rewards)
            done = torch.stack(dones)
            value = torch.stack(values)
            bootstrap = torch.stack(next_values)
            advantage = torch.zeros_like(reward)
            running = torch.zeros(env.count, device=env.device)
            for index in reversed(range(horizon)):
                delta = reward[index] + gamma * bootstrap[index] - value[index]
                running = delta + gamma * lam * (~done[index]) * running
                advantage[index] = running
            returns = (advantage + value).flatten()
            advantage = advantage.flatten()
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        obs_batch = torch.stack(observations).flatten(0, 1)
        action_batch = torch.stack(actions).flatten(0, 1)
        old_logprob = torch.stack(logprobs).flatten()
        batch_size = len(returns)
        kl = torch.tensor(0.0, device=env.device)
        for _ in range(config.get("epochs", 4)):
            permutation = torch.randperm(batch_size, device=env.device)
            for indices in permutation.split(config.get("minibatch_size", 4096)):
                dist = policy.distribution(obs_batch[indices])
                logratio = dist.log_prob(action_batch[indices]).sum(-1) - old_logprob[indices]
                ratio = logratio.exp()
                surrogate = torch.minimum(ratio * advantage[indices],
                                          ratio.clamp(0.8, 1.2) * advantage[indices])
                value_loss = (policy.value(obs_batch[indices]) - returns[indices]).square().mean()
                entropy = dist.entropy()
                if spin:
                    sample = dist.rsample()
                    entropy = entropy + 2 * (np.log(2) - sample - nn.functional.softplus(-2 * sample))
                loss = -surrogate.mean() + 0.5 * value_loss - entropy_cost * entropy.sum(-1).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite PPO loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                kl = ((ratio - 1) - logratio).mean().detach()
            if kl > 0.03:
                break
        steps += horizon * env.count
        if iteration % config.get("log_every", 10) == 0:
            row = {"iteration": iteration, "steps": steps,
                   "seconds": time.monotonic() - started, "reward": reward.mean().item(),
                   "value_loss": value_loss.item(), "approx_kl": kl.item(),
                   "episodes_in_window": len(recent)}
            if recent:
                row.update(mean_return=float(np.mean([x[0] for x in recent])),
                           drop_rate=float(np.mean([x[2] for x in recent])))
                row["net_turns_per_episode" if spin else "goals_per_episode"] = float(
                    np.mean([x[1] for x in recent]))
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
        if iteration % config.get("save_every", 100) == 0:
            save_checkpoint(output / f"iteration_{iteration:05d}.pt", policy, optimizer,
                            config, iteration, steps)
        if time.monotonic() - started > config.get("max_seconds", 3600):
            break
    save_checkpoint(output / "final.pt", policy, optimizer, config, iteration, steps)
    (output / "TRAINING_DONE.json").write_text(json.dumps({"iterations": iteration, "steps": steps,
                                                          "seconds": time.monotonic() - started}))
    log.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--init-from", type=Path, help="Fine-tune the model weights with a fresh optimizer")
    args = parser.parse_args()
    train(json.loads(args.config.read_text()), args.output, init_from=args.init_from)


if __name__ == "__main__":
    main()
