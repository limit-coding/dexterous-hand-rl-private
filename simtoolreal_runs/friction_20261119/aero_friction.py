"""Paired ten-second friction stress test for the released Aero rotate-z policy."""
import argparse
import copy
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
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.env = "AeroCubeRotateZAxis"
args.num_envs = 128
args.output.mkdir(parents=True, exist_ok=True)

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

def z_increment(q0, q1):
    # wxyz (MuJoCo). World-frame delta q1 * q0^-1, projected on z.
    w0, v0 = q0[..., :1], -q0[..., 1:]
    w1, v1 = q1[..., :1], q1[..., 1:]
    w = w1*w0 - (v1*v0).sum(-1, keepdims=True)
    v = w1*v0 + w0*v1 + jp.cross(v1, v0)
    sign = jp.where(w < 0, -1., 1.)
    w, v = w*sign, v*sign
    angle = 2*jp.arctan2(jp.linalg.norm(v, axis=-1), w[..., 0])
    direction = v / jp.maximum(jp.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    return angle * direction[..., 2]



model = env.mj_model
floor = model.geom("floor").id
shapes = np.flatnonzero(((model.geom_contype != 0) | (model.geom_conaffinity != 0)) &
                        (np.arange(model.ngeom) != floor))
assert model.npair == 0 and model.geom("cube").id in shapes
cube_qpos = model.joint("cube_freejoint").qposadr[0]
cube_quat = slice(cube_qpos + 3, cube_qpos + 7)
keys = jax.random.split(jax.random.PRNGKey(20261115), args.num_envs)
start = jax.jit(jax.vmap(env.reset))(keys)
act_keys = jax.random.split(jax.random.PRNGKey(0), args.num_envs)

@jax.jit
def step_with_friction(state, friction):
    trial = copy.copy(env)
    trial._mjx_model = env.mjx_model.replace(geom_friction=friction)
    actions, _ = policy(state.obs, act_keys)
    return jax.vmap(trial.step)(state, actions)

for mu in (0.8, 0.4, 0.2):
    friction = env.mjx_model.geom_friction.at[shapes, 0].set(mu)
    assert np.allclose(np.asarray(friction)[shapes, 0], mu)
    state = start
    positions = [np.asarray(state.data.qpos)]
    active = np.ones(args.num_envs, dtype=bool)
    drop_step = np.full(args.num_envs, -1)
    turns = np.zeros(args.num_envs)
    for t in range(1, 201):
        state = step_with_friction(state, friction)
        new = np.asarray(state.data.qpos)
        assert np.isfinite(new).all()
        turns += np.where(active, np.asarray(z_increment(positions[-1][:,cube_quat], new[:,cube_quat])), 0) / (2*np.pi)
        dropped = np.asarray(state.done, dtype=bool)
        drop_step[active & dropped] = t
        active &= ~dropped
        positions.append(new)
    np.savez_compressed(args.output / f"aero_{mu}.npz", qpos=positions, drop_step=drop_step, turns=turns, dt=env.dt)
    print("RESULT",mu,"drops",int((~active).sum()),"median turns",float(np.median(turns)),flush=True)
