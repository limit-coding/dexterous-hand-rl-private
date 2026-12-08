"""Independent first-episode scoring for Aero-style GMH15 checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .spin import SpinConfig, SpinEnv
from .train import Policy


@torch.inference_mode()
def evaluate(checkpoint, output, *, count, seconds, seed, backend, hold, varied, env_settings=None):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    settings = dict(saved["config"]["env"] if env_settings is None else env_settings)
    settings.update(num_envs=count, episode_seconds=seconds, seed=seed)
    if backend:
        settings.update(backend=backend, device="cpu" if backend == "cpu" else "cuda:0")
    if not varied:
        settings.update(encoder_noise=0, action_gain_jitter=0, delay_probability=0,
                        sample_hold_probability=0, friction_jitter=0)
    env = SpinEnv(SpinConfig(**settings))
    slow_feedback = env.slow_io[:, 0].cpu().numpy().copy()
    policy = Policy(env.obs_dim, env.action_dim, actor_obs_dim=env.actor_obs_dim, aero_style=True)
    policy.load_state_dict(saved["policy"])
    policy.to(env.device).eval().requires_grad_(False)
    alive = torch.ones(count, dtype=torch.bool, device=env.device)
    drops = torch.zeros_like(alive)
    invalid = torch.zeros_like(alive)
    zero = torch.zeros(count, env.action_dim, device=env.device)
    obs = env.observe()
    angles = []
    indices = torch.arange(min(8, count), device=env.device)
    poses = [env.sim.qpos[indices].clone()]
    for _ in range(round(seconds / env.config.control_dt)):
        action = zero if hold else policy.command(policy.distribution(obs).mean)
        obs, _, done, info = env.step(action, reset_done=False)
        angles.append(torch.where(alive, info["radians"], 0.0))
        poses.append(torch.where(alive[indices, None], env.sim.qpos[indices], poses[-1]).clone())
        drops |= alive & info["drop"]
        invalid |= alive & info["invalid"]
        alive &= ~done
        ids = (done & info["drop"]).nonzero(as_tuple=True)[0]
        if len(ids):
            env.reset(ids)
            env.randomize_reset(ids)
            obs = env.observe()

    delta = torch.stack(angles).cpu().numpy().astype(np.float64)
    cum = np.vstack((np.zeros(count), delta.cumsum(axis=0)))
    dt = env.config.control_dt
    end = cum[-1] / (2 * np.pi)
    tail = (cum[-1] - cum[-1 - min(len(delta), round(10 / dt))]) / (2 * np.pi)
    window = min(len(delta), round(2 / dt))
    min2 = np.rad2deg(np.min(cum[window:] - cum[:-window], axis=0))
    drops, invalid = drops.cpu().numpy(), invalid.cpu().numpy()
    survived = ~(drops | invalid)
    one_turn = survived & (end >= 1.0)
    continuous = one_turn & (tail >= 0.10) & (min2 >= 15)
    strict = survived & (end >= 6.0) & (tail >= 1.0) & (min2 >= 15)
    by_feedback = {}
    for slow in (False, True):
        group = slow_feedback == slow
        if group.any():
            frequency = 1 / (dt * (2 if slow else 1))
            by_feedback[f"{frequency:g}_hz"] = {
                "count": int(group.sum()), "drops": int((group & drops).sum()),
                "one_turn_no_drop": int((group & one_turn).sum()),
                "strict_six_turns": int((group & strict).sum()),
            }
    report = {
        "checkpoint": str(checkpoint), "iteration": saved["iteration"], "train_steps": saved["steps"],
        "count": count, "seconds": seconds, "seed": seed, "axis": list(env.config.spin_axis),
        "control_dt": dt, "zero_action": hold, "randomized_latency_gain_and_noise": varied,
        "environment": settings,
        "drops": int(drops.sum()), "invalid": int(invalid.sum()),
        "one_turn_no_drop": int(one_turn.sum()), "continuous_one_turn": int(continuous.sum()),
        "strict_six_turns": int(strict.sum()), "median_signed_turns": float(np.median(end)),
        "median_last_10s_turns": float(np.median(tail)),
        "median_worst_2s_deg": float(np.median(min2)),
        "by_feedback_frequency": by_feedback,
        "per_episode": [dict(turns=float(t), last_10s=float(last), worst_2s_deg=float(worst),
                             drop=bool(d), invalid=bool(i))
                        for t, last, worst, d, i in zip(end, tail, min2, drops, invalid, strict=True)],
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "traces.npz", qpos=torch.stack(poses).cpu().numpy(), radians=delta)
    tmp = output / "summary.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(output / "summary.json")
    print(json.dumps({k: v for k, v in report.items() if k != "per_episode"}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--backend", choices=["cpu", "warp"])
    parser.add_argument("--hold", action="store_true")
    parser.add_argument("--varied", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate(args.checkpoint, args.output, count=args.count, seconds=args.seconds, seed=args.seed,
             backend=args.backend, hold=args.hold, varied=args.varied)


if __name__ == "__main__":
    main()
