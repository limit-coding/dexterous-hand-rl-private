"""Peak finger joint speeds under abrupt motor commands, for a given servo setting.

Alternates the seven motor targets between fully open and fully closed every 25
control steps (bypassing actionDelta) and reports per-finger peak joint speed.
"""
from isaacgym import gymapi  # noqa: F401  (must precede torch)
import argparse
import json

from hydra import compose, initialize
from omegaconf import OmegaConf
import torch
import isaacgymenvs  # noqa: F401
from isaacgymenvs.tasks.gmh15_cube import GMH15Cube

parser = argparse.ArgumentParser()
parser.add_argument("overrides", nargs="*")
args = parser.parse_args()
with initialize(version_base="1.1", config_path="code/isaacgymenvs/cfg"):
    cfg = compose(config_name="config", overrides=[
        "task=GMH15CubeSpin", "train=SimToolRealLSTMAsymmetricPPO", "task.env.numEnvs=6",
        "task.env.episodeLength=1000000", *args.overrides])
env = GMH15Cube(OmegaConf.to_container(cfg.task, resolve=True), "cuda:0", "cuda:0", -1, True)
zeros = torch.zeros((6, env.num_acts), device="cuda:0")
peak = torch.zeros(15, device="cuda:0")
env.reset_idx(torch.arange(6, device="cuda:0"))
for t in range(200):
    env.motor_targets = torch.full_like(env.motor_targets, float((t // 25) % 2))
    env.targets[:] = env.closure_to_joints(env.motor_targets)
    env.gym.set_dof_position_target_tensor(env.sim, __import__("isaacgym").gymtorch.unwrap_tensor(env.targets))
    for _ in range(int(cfg.task.env.controlFrequencyInv)):
        env.gym.simulate(env.sim)
    env.gym.fetch_results(env.sim, True)
    env.gym.refresh_dof_state_tensor(env.sim)
    v = env.dof_states[:, env.canonical_indices, 1].abs().max(0).values
    peak = torch.maximum(peak, v)
names = ["thumb", "index", "middle", "ring", "pinky"]
out = {n: round(float(peak[3*i:3*i+3].max()), 2) for i, n in enumerate(names)}
print("PEAK_JOINT_SPEED", json.dumps({"overrides": args.overrides, "rad_per_s": out}), flush=True)
