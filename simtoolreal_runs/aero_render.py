"""Render an Aero rotate-z policy rollout to mp4 (2x2 grid of independent episodes).

Rolls out with MJX like aero_eval.py, records qpos, then renders each frame with the
CPU MuJoCo renderer (EGL) and pipes raw RGB frames to ffmpeg. Each tile is labelled
with its running net z rotation (turns) via a burned-in bar, no font dependency.
"""
import argparse
import functools
import subprocess
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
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
parser.add_argument("--steps", type=int, default=400)
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--width", type=int, default=480)
parser.add_argument("--height", type=int, default=360)
parser.add_argument("--camera", default=None, help="named camera; default is a close-up free camera")
parser.add_argument("--distance", type=float, default=0.28)
parser.add_argument("--azimuth", type=float, default=150)
parser.add_argument("--elevation", type=float, default=-35)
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
params = (ppo_checkpoint.load(args.params.resolve()) if args.params.is_dir()
          else model.load_params(str(args.params)))
n = 4
policy = jax.jit(jax.vmap(make_inference_fn(params, deterministic=True)))
reset_fn, step_fn = jax.jit(jax.vmap(env.reset)), jax.jit(jax.vmap(env.step))
state = reset_fn(jax.random.split(jax.random.PRNGKey(args.seed), n))
qpos, turns = [np.asarray(state.data.qpos)], [np.zeros(n)]


def yaw(q):  # wxyz, rotation about world z of the cube
    return np.arctan2(2*(q[:, 0]*q[:, 3] + q[:, 1]*q[:, 2]), 1 - 2*(q[:, 2]**2 + q[:, 3]**2))


cube_q = lambda s: np.asarray(jax.vmap(env.get_cube_orientation)(s.data))
prev, total, alive = yaw(cube_q(state)), np.zeros(n), np.ones(n, bool)
key = jax.random.PRNGKey(0)
for _ in range(args.steps):
    action, _ = policy(state.obs, jax.random.split(key, n))
    state = step_fn(state, action)
    y = yaw(cube_q(state))
    total += np.where(alive, (y - prev + np.pi) % (2*np.pi) - np.pi, 0)
    alive &= ~np.asarray(state.done).astype(bool)
    prev = y
    qpos.append(np.asarray(state.data.qpos))
    turns.append(total / (2*np.pi))

mj_model = env.mj_model
data = mujoco.MjData(mj_model)
renderer = mujoco.Renderer(mj_model, height=args.height, width=args.width)
cam = mujoco.MjvCamera()
data.qpos[:] = qpos[0][0]
mujoco.mj_forward(mj_model, data)
cam.lookat[:] = data.xpos[mj_model.body("cube").id]
cam.distance, cam.azimuth, cam.elevation = args.distance, args.azimuth, args.elevation
fps = round(1 / env.dt)
H, Wd = 2*args.height, 2*args.width
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                       "-s", f"{Wd}x{H}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p",
                       "-vcodec", "libx264", "-crf", "20", str(args.output)], stdin=subprocess.PIPE)
for t, (q, tr) in enumerate(zip(qpos, turns)):
    tiles = []
    for i in range(n):
        data.qpos[:] = q[i]
        mujoco.mj_forward(mj_model, data)
        renderer.update_scene(data, camera=args.camera if args.camera else cam)
        img = renderer.render().copy()
        # Progress bar along the bottom: one full width = 5 turns; a tick per completed turn.
        frac = np.clip(tr[i] / 5, 0, 1)
        img[-10:, :int(frac * args.width)] = (60, 200, 90)
        for k in range(1, 5):
            img[-14:, int(k/5*args.width)-1:int(k/5*args.width)+1] = (255, 255, 255)
        tiles.append(img)
    frame = np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))
    ff.stdin.write(frame.tobytes())
    if t == len(qpos) // 2:
        np.save(args.output.with_suffix(".mid.npy"), frame)
ff.stdin.close()
ff.wait()
print("RENDERED", args.output, "fps", fps, "frames", len(qpos), "final_turns", np.round(turns[-1], 2).tolist(),
      "alive", alive.tolist(), flush=True)
