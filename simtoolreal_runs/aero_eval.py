"""Evaluate an Aero Hand Open rotate-z brax policy in MuJoCo Playground (MJX).

Reports per-episode net cube rotation about world z (from adjacent quaternions),
drops, and rotation rate, for the released policy or a retrained one.
"""
import argparse
import functools
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from brax.io import model
from brax.training.agents.ppo import checkpoint as ppo_checkpoint
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo.train import train as ppo_train
from mujoco_playground import registry, wrapper
from mujoco_playground.config import manipulation_params

parser = argparse.ArgumentParser()
parser.add_argument("--params", type=Path, required=True)
parser.add_argument("--env", default="AeroCubeRotateZAxis")
parser.add_argument("--num-envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--seed", type=int, default=20261115)
parser.add_argument("--domain-randomize", action="store_true")
parser.add_argument("--zero-action", action="store_true")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

env = registry.load(args.env)
ppo_params = dict(manipulation_params.brax_ppo_config(args.env))
factory = functools.partial(ppo_networks.make_ppo_networks, **ppo_params.pop("network_factory"))
ppo_params.pop("num_timesteps", None)
ppo_params.update(num_evals=0, num_envs=8, num_eval_envs=8, batch_size=8, num_minibatches=1,
                  run_evals=False)
make_inference_fn, _, _ = ppo_train(environment=env, wrap_env_fn=wrapper.wrap_for_brax_training,
                                    network_factory=factory, num_timesteps=0, seed=1, **ppo_params)
# A released brax params file, or an orbax checkpoint directory written during training.
params = (ppo_checkpoint.load(args.params.resolve()) if args.params.is_dir()
          else model.load_params(str(args.params)))
policy = jax.jit(jax.vmap(make_inference_fn(params, deterministic=True)))

randomizer = registry.get_domain_randomizer(args.env) if args.domain_randomize else None
rng = jax.random.PRNGKey(args.seed)
randomization_fn = None if randomizer is None else functools.partial(
    randomizer, rng=jax.random.split(jax.random.PRNGKey(args.seed + 7), args.num_envs))
raw = wrapper.wrap_for_brax_training(env, randomization_fn=randomization_fn,
                                     episode_length=10**9, action_repeat=1)
reset_fn, step_fn = jax.jit(raw.reset), jax.jit(raw.step)


cube_quat = jax.jit(lambda state: jax.vmap(env.get_cube_orientation)(state.data))


def rotation_increment(q0, q1):
    # wxyz (MuJoCo). Rotation-vector components of world-frame delta q1 * q0^-1.
    w0, v0 = q0[..., :1], -q0[..., 1:]
    w1, v1 = q1[..., :1], q1[..., 1:]
    w = w1*w0 - (v1*v0).sum(-1, keepdims=True)
    v = w1*v0 + w0*v1 + jp.cross(v1, v0)
    sign = jp.where(w < 0, -1., 1.)
    w, v = w*sign, v*sign
    angle = 2*jp.arctan2(jp.linalg.norm(v, axis=-1), w[..., 0])
    direction = v / jp.maximum(jp.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    return angle[..., None] * direction


state = reset_fn(jax.random.split(rng, args.num_envs))
alive = np.ones(args.num_envs, bool)
invalid = np.zeros(args.num_envs, bool)
increments = np.zeros((args.steps, args.num_envs, 3))
q_prev = cube_quat(state)
act_rng = jax.random.PRNGKey(0)
for t in range(args.steps):
    if args.zero_action:
        action = jp.zeros((args.num_envs, env.action_size))
    else:
        action, _ = policy(state.obs, jax.random.split(act_rng, args.num_envs))
    state = step_fn(state, action)
    q = cube_quat(state)
    inc = np.asarray(rotation_increment(q_prev, q))
    finite = np.isfinite(inc).all(axis=-1)
    increments[t] = np.where((alive & finite)[:, None], inc, 0)
    invalid |= alive & ~finite
    alive &= finite & ~np.asarray(state.done).astype(bool)
    q_prev = q
cum = np.vstack((np.zeros(args.num_envs), increments[:, :, 2].cumsum(axis=0)))
total = cum[-1]
tail = (total - cum[-1 - min(args.steps, round(10 / env.dt))]) / (2 * np.pi)
window = min(args.steps, round(2 / env.dt))
min2 = np.rad2deg((cum[window:] - cum[:-window]).min(axis=0))
turns = total / (2 * np.pi)
xyz_turns = increments.sum(axis=0) / (2 * np.pi)
path_length = np.linalg.norm(increments, axis=-1).sum(axis=0)
z_efficiency = total / np.maximum(path_length, 1e-9)
seconds = args.steps * env.dt
summary = {
    "params": str(args.params), "env": args.env, "num_envs": args.num_envs, "seed": args.seed,
    "steps": args.steps, "seconds": seconds, "domain_randomize": args.domain_randomize,
    "zero_action": args.zero_action,
    "drop_count": int((~alive & ~invalid).sum()),
    "invalid_count": int(invalid.sum()),
    "net_z_rotation_rad_mean": float(total.mean()),
    "net_z_rotation_rad_median": float(np.median(total)),
    "median_signed_turns": float(np.median(turns)),
    "median_signed_xyz_turns": np.median(xyz_turns, axis=0).tolist(),
    "median_abs_xyz_net_turns": np.median(np.abs(xyz_turns), axis=0).tolist(),
    "median_signed_xyz_turns_survivors": np.median(xyz_turns[alive], axis=0).tolist() if alive.any() else None,
    "median_positive_z_fraction_of_rotation_path_survivors": float(np.median(z_efficiency[alive])) if alive.any() else None,
    "rotation_rate_rad_per_s_mean": float(total.mean() / seconds),
    "seconds_per_turn_median": float(seconds / np.median(turns)) if np.median(turns) > 0 else None,
    "fraction_at_least_one_turn": float((total >= 2*np.pi).mean()),
    "fraction_positive": float((total > 0).mean()),
    "one_turn_no_drop": int((alive & (turns >= 1)).sum()),
    "continuous_one_turn": int((alive & (turns >= 1) & (tail >= 0.10) & (min2 >= 15)).sum()),
    "strict_six_turns": int((alive & (turns >= 6) & (tail >= 1) & (min2 >= 15)).sum()),
    "median_last_10s_turns": float(np.median(tail)),
    "median_worst_2s_deg": float(np.median(min2)),
    "per_episode": [dict(turns=float(t), signed_xyz_turns=xyz.tolist(),
                         last_10s=float(last), worst_2s_deg=float(worst),
                         drop=not bool(held or bad), invalid=bool(bad))
                    for t, xyz, last, worst, held, bad in zip(turns, xyz_turns, tail, min2, alive, invalid, strict=True)],
}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(summary, indent=2))
print("AERO_EVAL", json.dumps({key: value for key, value in summary.items() if key != "per_episode"}), flush=True)
