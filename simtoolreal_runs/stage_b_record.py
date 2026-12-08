"""Replay Stage B open-loop knot sequences continuously and record a trace for rendering.

Uses the same task, seed, env count and settle procedure as stage_b_search.py, then
plays every saved segment of an axis back to back from env 0 (no state restores
between segments, so small restore drift present during the search is not reproduced
exactly). Writes qpos/goal/error in the layout gmh15_render.py expects, and prints the
per-segment hold error of this continuous replay.
"""
from isaacgym import gymapi, gymtorch  # noqa: F401  (must precede torch)
import argparse
import json
import math
from pathlib import Path

from hydra import compose, initialize
import numpy as np
from omegaconf import OmegaConf
import torch
import isaacgymenvs  # noqa: F401
from isaacgymenvs.tasks.gmh15_cube import GMH15Cube
from isaacgymenvs.tasks.gmh15_cube_terms import axis_angle_quat, geodesic_angle, quat_multiply

AXES = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0),
        "+Z": (0, 0, 1), "-Z": (0, 0, -1)}
parser = argparse.ArgumentParser()
parser.add_argument("--results", type=Path, required=True)
parser.add_argument("--axis", required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
saved = json.loads(args.results.read_text())
a = {k: v for k, v in saved["args"].items()}
knots_n, move, hold = int(a["knots"]), int(a["move_steps"]), int(a["hold_steps"])
degrees, N = float(a["degrees"]), int(a["candidates"]) * int(a["copies"])
torch.manual_seed(int(a["seed"]))
np.random.seed(int(a["seed"]))
dev = "cuda:0"
with initialize(version_base="1.1", config_path="code/isaacgymenvs/cfg"):
    cfg = compose(config_name="config", overrides=[
        "task=GMH15CubeV2", "train=SimToolRealLSTMAsymmetricPPO",
        f"task.env.numEnvs={N}", "task.env.episodeLength=1000000"])
env = GMH15Cube(OmegaConf.to_container(cfg.task, resolve=True), dev, dev, -1, True)
delta_max = float(cfg.task.env.actionDelta)
zeros = torch.zeros((N, env.num_acts), device=dev)
trace = {"qpos": [], "goal": [], "error": []}


def step(motor, goal_q):
    env.motor_targets = motor.clone()
    env.step(zeros)
    env.reset_buf[:] = 0
    cube = env.root_states[0, 1]
    trace["qpos"].append(torch.cat((env.dof_states[0, env.canonical_indices, 0], cube[:3],
                                    cube[[6, 3, 4, 5]])).cpu().numpy())
    trace["goal"].append(goal_q[[3, 0, 1, 2]].cpu().numpy())
    return float(geodesic_angle(cube[None, 3:7], goal_q[None])[0])


def expand(knots, start):
    pts = torch.cat((torch.zeros((1, 7), device=dev), knots), 0)
    t = torch.linspace(0, knots_n, move, device=dev)
    lo = t.floor().long().clamp(max=knots_n-1)
    frac = (t - lo)[:, None]
    raw = start + pts[lo] * (1-frac) + pts[lo+1] * frac
    out, current = [], start.clone()
    for i in range(move):
        current = current + (raw[i].clamp(0, 1) - current).clamp(-delta_max, delta_max)
        out.append(current)
    return out


env.reset_idx(torch.arange(N, device=dev))
q0 = None
for _ in range(int(a["settle_steps"])):
    env.motor_targets = env.motor_targets.clone()
    env.step(zeros)
    env.reset_buf[:] = 0
q0 = env.root_states[0, 1, 3:7].clone()
axis = torch.tensor(AXES[args.axis], dtype=torch.float32, device=dev)
forward_q = quat_multiply(axis_angle_quat(axis[None], math.radians(degrees)), q0[None])[0]
# Short lead-in so the video starts from the settled grasp.
for _ in range(25):
    err = step(env.motor_targets, q0)
    trace["error"].append(err)
report = []
for seg in saved["axes"][args.axis]:
    goal_q = forward_q if seg["direction"] == "forward" else q0
    seq = expand(torch.tensor(seg["knots"], device=dev), env.motor_targets[0])
    errs = []
    for i in range(move + hold):
        motor = seq[min(i, move-1)][None].expand(N, 7)
        err = step(motor, goal_q)
        trace["error"].append(err)
        errs.append(err)
    final = math.degrees(float(np.mean(errs[-20:])))
    report.append({"segment": seg["segment"], "direction": seg["direction"],
                   "search_exact_success": seg["exact_success"],
                   "continuous_replay_hold_error_deg": round(final, 2)})
    print("SEGMENT", json.dumps(report[-1]), flush=True)
args.output.parent.mkdir(parents=True, exist_ok=True)
np.savez(args.output, qpos=np.stack(trace["qpos"])[:, None], goal=np.stack(trace["goal"])[:, None],
         error=np.array(trace["error"])[:, None], dt=env.control_dt)
print("RECORDED", args.output, len(trace["qpos"]), "steps", flush=True)
