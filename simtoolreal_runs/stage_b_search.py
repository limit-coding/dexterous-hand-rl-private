"""Stage B: open-loop seven-input trajectory search for 15-degree cube turns.

Robust CEM in Isaac Gym. Every candidate is a piecewise-linear sequence of the
seven measured7 motor targets, rate-limited exactly like the policy
(actionDelta per 20 ms control step), and is scored by real physics steps in
several copies with small cube-pose perturbations.

A segment succeeds when, during the final hold window, the geodesic error to
its goal stays below the tolerance, the cube angular speed stays below
1 rad/s, and the cube is not dropped. After a forward turn, the search
continues from the reached state back to the start orientation, then forward
again (round trips), to test that the grasp supports the next manipulation.
"""
from isaacgym import gymapi, gymtorch  # noqa: F401  (must precede torch)
import argparse
import json
import math
import time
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
parser.add_argument("--axes", default="+X,-X,+Y,-Y,+Z,-Z")
parser.add_argument("--degrees", type=float, default=15)
parser.add_argument("--tolerance", type=float, default=5)
parser.add_argument("--candidates", type=int, default=256)
parser.add_argument("--copies", type=int, default=4, help="perturbed rollouts per candidate")
parser.add_argument("--elites", type=int, default=24)
parser.add_argument("--iterations", type=int, default=25)
parser.add_argument("--move-steps", type=int, default=60)
parser.add_argument("--hold-steps", type=int, default=30)
parser.add_argument("--knots", type=int, default=8)
parser.add_argument("--init-std", type=float, default=.3)
parser.add_argument("--round-trips", type=int, default=3)
parser.add_argument("--trials", type=int, default=20, help="perturbed open-loop replays per segment")
parser.add_argument("--pos-noise", type=float, default=.0005, help="m, per axis")
parser.add_argument("--rot-noise", type=float, default=1.0, help="deg")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--settle-steps", type=int, default=200)
parser.add_argument("--settle-only", action="store_true")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
N = args.candidates * args.copies
dev = "cuda:0"
tol = math.radians(args.tolerance)

with initialize(version_base="1.1", config_path="code/isaacgymenvs/cfg"):
    cfg = compose(config_name="config", overrides=[
        "task=GMH15CubeV2", "train=SimToolRealLSTMAsymmetricPPO",
        f"task.env.numEnvs={N}", "task.env.episodeLength=1000000"])
env = GMH15Cube(OmegaConf.to_container(cfg.task, resolve=True), dev, dev, -1, True)
delta_max = float(cfg.task.env.actionDelta)
zeros = torch.zeros((N, env.num_acts), device=dev)
all_ids = torch.arange(N, device=dev)


def step_with_targets(motor):
    """Command absolute motor targets; delta-mode env with zero action keeps them."""
    env.motor_targets = motor.clone()
    env.step(zeros)
    env.reset_buf[:] = 0  # never auto-reset; dropped copies are scored as failures


def capture(i):
    return {"root": env.root_states[i].clone(), "dof": env.dof_states[i].clone(),
            "motor": env.motor_targets[i].clone()}


def restore(snap, perturb):
    """Broadcast one state to every env; copies with perturb=True get pose noise."""
    env.root_states[:] = snap["root"]
    env.dof_states[:] = snap["dof"]
    env.dof_states[:, :, 1] = 0
    env.root_states[:, :, 7:] = 0
    if perturb.any():
        k = int(perturb.sum())
        env.root_states[perturb, 1, :3] += (torch.rand((k, 3), device=dev)*2-1) * args.pos_noise
        axis = torch.nn.functional.normalize(torch.randn((k, 3), device=dev), dim=-1)
        angle = (torch.rand(k, device=dev)*2-1) * math.radians(args.rot_noise)
        env.root_states[perturb, 1, 3:7] = quat_multiply(axis_angle_quat(axis, angle),
                                                         env.root_states[perturb, 1, 3:7])
    env.motor_targets = snap["motor"].repeat(N, 1)
    env.targets[:] = env.closure_to_joints(env.motor_targets)
    actor_ids = torch.arange(2*N, device=dev, dtype=torch.int32)
    env.gym.set_actor_root_state_tensor_indexed(env.sim, gymtorch.unwrap_tensor(env.root_states),
                                                gymtorch.unwrap_tensor(actor_ids), 2*N)
    hand_ids = (2*all_ids).to(torch.int32)
    env.gym.set_dof_state_tensor_indexed(env.sim, gymtorch.unwrap_tensor(env.dof_states),
                                         gymtorch.unwrap_tensor(hand_ids), N)
    env.gym.set_dof_position_target_tensor(env.sim, gymtorch.unwrap_tensor(env.targets))
    env.reset_buf[:] = 0
    env.progress_buf[:] = 0


def expand(knots, start):
    """Knot offsets (B, K, 7) -> rate-limited absolute targets (B, T, 7)."""
    b = knots.shape[0]
    pts = torch.cat((torch.zeros((b, 1, 7), device=dev), knots), dim=1)
    t = torch.linspace(0, args.knots, args.move_steps, device=dev)
    lo = t.floor().long().clamp(max=args.knots-1)
    frac = (t - lo)[None, :, None]
    raw = start + pts[:, lo] * (1-frac) + pts[:, lo+1] * frac
    out, current = [], start.expand(b, 7).clone()
    for i in range(args.move_steps):
        current = (current + (raw[:, i].clamp(0, 1) - current).clamp(-delta_max, delta_max))
        out.append(current)
    return torch.stack(out, 1)


def rollout(motor_seq, goal):
    """motor_seq (N, T, 7). Returns per-env metrics."""
    hold_err = torch.zeros(N, device=dev)
    ok = torch.ones(N, dtype=torch.bool, device=dev)
    dropped = torch.zeros_like(ok)
    hold_speed = torch.zeros(N, device=dev)
    pos_dev = torch.zeros(N, device=dev)
    for i in range(args.move_steps + args.hold_steps):
        step_with_targets(motor_seq[:, min(i, args.move_steps-1)])
        cube = env.root_states[:, 1]
        dropped |= env.extras["drop"].bool()
        if i >= args.move_steps:
            err = geodesic_angle(cube[:, 3:7], goal)
            speed = cube[:, 10:13].norm(dim=-1)
            hold_err += err / args.hold_steps
            hold_speed += speed / args.hold_steps
            if i >= args.move_steps + args.hold_steps - 20:  # 0.4 s criterion window
                ok &= (err < tol) & (speed < 1)
    pos_dev = (env.root_states[:, 1, :3] - env.cube_position).norm(dim=-1)
    ok &= ~dropped
    return {"hold_err": hold_err, "hold_speed": hold_speed, "dropped": dropped,
            "success": ok, "pos_dev": pos_dev}


def cost(m):
    return (torch.rad2deg(m["hold_err"]) + 2 * m["hold_speed"] + 100 * m["dropped"].float()
            + 1000 * (m["pos_dev"] - .01).clamp_min(0))


perturb_mask = (all_ids % args.copies) != 0


def search(snap, goal):
    mean = torch.zeros((args.knots, 7), device=dev)
    std = torch.full_like(mean, args.init_std)
    best = (float("inf"), None, 0.)
    history = []
    for it in range(args.iterations):
        knots = mean + std * torch.randn((args.candidates, args.knots, 7), device=dev)
        if best[1] is not None:
            knots[0] = best[1]
        seq = expand(knots, snap["motor"])
        restore(snap, perturb_mask)
        m = rollout(seq.repeat_interleave(args.copies, 0), goal)
        c = cost(m).view(args.candidates, args.copies).mean(1)
        rate = m["success"].float().view(args.candidates, args.copies).mean(1)
        order = torch.argsort(c)
        elite = knots[order[:args.elites]]
        mean = .3 * mean + .7 * elite.mean(0)
        std = (.3 * std + .7 * elite.std(0)).clamp_min(.02)
        if c[order[0]] < best[0]:
            best = (float(c[order[0]]), knots[order[0]].clone(), float(rate[order[0]]))
        history.append({"iteration": it, "best_cost": best[0], "best_success_rate": best[2],
                        "iteration_min_cost": float(c[order[0]]),
                        "candidates_all_copies_success": int((rate == 1).sum())})
    return best, history


def replay(snap, knots, goal):
    """Open-loop replay: env 0 exact, envs 1..trials perturbed. Returns stats and env-0 end state."""
    seq = expand(knots[None], snap["motor"]).expand(N, -1, -1)
    mask = torch.zeros(N, dtype=torch.bool, device=dev)
    mask[1:args.trials+1] = True
    restore(snap, mask)
    m = rollout(seq, goal)
    trial = slice(1, args.trials+1)
    return {
        "exact_success": bool(m["success"][0]),
        "exact_error_deg": float(torch.rad2deg(m["hold_err"][0])),
        "perturbed_success": int(m["success"][trial].sum()),
        "perturbed_trials": args.trials,
        "perturbed_error_deg_median": float(torch.rad2deg(m["hold_err"][trial]).median()),
        "perturbed_drops": int(m["dropped"][trial].sum()),
        "position_deviation_mm": float(m["pos_dev"][0] * 1000),
        "motor_at_limit_fraction": float(((seq[0] <= 1e-4) | (seq[0] >= 1-1e-4)).float().mean()),
    }, capture(0)


# Settle the reset grasp, then check the restored grasp holds still.
env.reset_idx(all_ids)
for i in range(args.settle_steps):
    step_with_targets(env.motor_targets)
    if i % 25 == 24:
        print("SETTLE_SPEED", i+1, float(env.root_states[0, 1, 7:13].norm()), flush=True)
start = capture(0)
restore(start, torch.zeros(N, dtype=torch.bool, device=dev))
q0 = start["root"][1, 3:7]
for _ in range(50):
    step_with_targets(env.motor_targets)
drift = torch.rad2deg(geodesic_angle(env.root_states[:, 1, 3:7], q0[None]))
settle_drift = float(drift.max())
print("SETTLE_DRIFT_DEG max", settle_drift, "median", float(drift.median()), flush=True)
if args.settle_only:
    raise SystemExit

results = {"args": {k: str(v) for k, v in vars(args).items()},
           "settle_drift_deg_max_over_envs": settle_drift,
           "start_motor_targets": start["motor"].tolist(), "axes": {}}
for name in args.axes.split(","):
    axis = torch.tensor(AXES[name], dtype=torch.float32, device=dev)
    snap, segments = start, []
    for seg in range(2 * args.round_trips):
        direction = 1 if seg % 2 == 0 else -1
        # Forward segments rotate by +degrees from q0; return segments go back to q0.
        goal_q = q0 if direction < 0 else quat_multiply(
            axis_angle_quat(axis[None], math.radians(args.degrees)), q0[None])[0]
        goal = goal_q[None].expand(N, 4)
        t0 = time.time()
        best, history = search(snap, goal)
        stats, end = replay(snap, best[1], goal)
        record = {"segment": seg, "direction": "forward" if direction > 0 else "return",
                  "search_seconds": round(time.time() - t0, 1), "best_cost": best[0],
                  "search_success_rate_of_best": best[2], **stats,
                  "knots": best[1].tolist(), "history": history}
        segments.append(record)
        print("SEGMENT", name, json.dumps({k: v for k, v in record.items()
                                           if k not in ("knots", "history")}), flush=True)
        if not stats["exact_success"]:
            break
        snap = end
    results["axes"][name] = segments
    (args.output / "results.json").write_text(json.dumps(results, indent=2))
print("SEARCH_COMPLETE", flush=True)
