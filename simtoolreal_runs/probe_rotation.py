"""Measure local cube rotation responses to matched positive/negative inputs."""
from isaacgym import gymapi, gymtorch
import argparse
import json
from pathlib import Path

from hydra import compose, initialize
from omegaconf import OmegaConf
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from isaacgymenvs.tasks.gmh15_cube import GMH15Cube

parser = argparse.ArgumentParser()
parser.add_argument("--control", choices=["measured7", "independent15"], required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--strength", type=float, default=.2)
args = parser.parse_args()
actions_count = 7 if args.control == "measured7" else 15
count = 2 * actions_count + 1
torch.manual_seed(123)
with initialize(version_base="1.1", config_path="code/isaacgymenvs/cfg"):
    cfg = compose(config_name="config", overrides=[
        "task=GMH15Cube", "train=SimToolRealLSTMAsymmetricPPO",
        f"task.env.numEnvs={count}", f"task.env.control={args.control}"])
env = GMH15Cube(OmegaConf.to_container(cfg.task, resolve=True), "cuda:0", "cuda:0", -1, True)
env.root_states[:, 1, :3] = env.cube_position
ids = torch.arange(1, 2*count, 2, dtype=torch.int32, device="cuda:0")
env.gym.set_actor_root_state_tensor_indexed(env.sim, gymtorch.unwrap_tensor(env.root_states),
                                           gymtorch.unwrap_tensor(ids), count)
zero = torch.zeros((count, actions_count), device="cuda:0")
bad = torch.zeros(count, dtype=torch.bool, device="cuda:0")
for _ in range(150):
    _, _, done, info = env.step(zero)
    bad |= done.bool() | info["invalid"].bool()
initial = env.root_states[:, 1, 3:7].cpu().numpy().copy()
initial_joints = env.dof_states[:, :, 0].cpu().numpy().copy()
initial_contact_forces = env.contact_forces.norm(dim=-1).cpu().numpy().copy()
perturbation = zero.clone()
for joint in range(actions_count):
    perturbation[2*joint, joint] = args.strength
    perturbation[2*joint+1, joint] = -args.strength
for _ in range(5):
    _, _, done, info = env.step(perturbation)
    bad |= done.bool() | info["invalid"].bool()
pulse_contact_forces = env.contact_forces.norm(dim=-1).cpu().numpy().copy()
for _ in range(25):
    _, _, done, info = env.step(zero)
    bad |= done.bool() | info["invalid"].bool()
final = env.root_states[:, 1, 3:7].cpu().numpy().copy()
vectors = (Rotation.from_quat(final) * Rotation.from_quat(initial).inv()).as_rotvec()
total_motor_change = args.strength * .025 * 5
jacobian = (vectors[0:-1:2] - vectors[1:-1:2]).T / (2*total_motor_change)
singular_values = np.linalg.svd(jacobian, compute_uv=False)
result = {
    "control": args.control, "strength": args.strength,
    "settle_seconds": 3, "pulse_seconds": .1, "response_seconds": .5,
    "normalized_input_change": total_motor_change,
    "input_names": (["index", "middle", "ring", "pinky", "thumb_0", "thumb_1", "thumb_2"]
                    if args.control == "measured7" else env.dof_names),
    "body_names": env.gym.get_actor_rigid_body_names(env.envs[0], 0) + ["cube"],
    "initial_contact_force_norms": initial_contact_forces.tolist(),
    "pulse_contact_force_norms": pulse_contact_forces.tolist(),
    "final_contact_force_norms": env.contact_forces.norm(dim=-1).cpu().tolist(),
    "final_angular_speeds": env.root_states[:, 1, 10:13].norm(dim=-1).cpu().tolist(),
    "invalid_or_dropped_lanes": bad.cpu().tolist(),
    "rotation_responses_degrees": np.rad2deg(vectors).tolist(),
    "response_matrix_rad_per_normalized_input": jacobian.tolist(),
    "singular_values": singular_values.tolist(),
    "joint_changes_rad": (env.dof_states[:, :, 0].cpu().numpy()-initial_joints).tolist(),
    "interpretation_limit": "Local finite differences at one grasp, including contact nonlinearity. Global reachability and hardware controllability remain unverified.",
}
args.output.write_text(json.dumps(result, indent=2))
print("PROBE_COMPLETE", args.control, "singular_values", singular_values,
      "bad_lanes", int(bad.sum()), flush=True)
