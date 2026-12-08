from isaacgym import gymapi
import argparse
import json
from pathlib import Path

from hydra import compose, initialize
from omegaconf import OmegaConf
import torch
import isaacgymenvs
from isaacgymenvs.tasks.gmh15_cube import GMH15Cube

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--num-envs", type=int, default=64)
args = parser.parse_args()
torch.manual_seed(100)
with initialize(version_base="1.1", config_path="code/isaacgymenvs/cfg"):
    cfg = compose(config_name="config", overrides=[
        "task=GMH15Cube", "train=SimToolRealLSTMAsymmetricPPO",
        f"task.env.numEnvs={args.num_envs}"])
env = GMH15Cube(OmegaConf.to_container(cfg.task, resolve=True), "cuda:0", "cuda:0", -1, True)
print("INITIAL_ROOT", env.root_states[0].cpu().tolist(), flush=True)
print("INITIAL_JOINTS", env.dof_states[0].cpu().tolist(), flush=True)
print("DOF_PROPERTIES", env.dof_props, flush=True)
dropped = torch.zeros(args.num_envs, dtype=torch.bool, device="cuda:0")
invalid = torch.zeros_like(dropped)
trace = []
for step in range(499):
    obs, reward, done, info = env.step(torch.zeros((args.num_envs, 7), device="cuda:0"))
    dropped |= info["drop"].bool()
    invalid |= info["invalid"].bool()
    if step % 5 == 0:
        trace.append({"step": step, "joints": env.dof_states[0, :, 0].cpu().tolist(),
                      "cube": env.root_states[0, 1].cpu().tolist(),
                      "tip_forces": env.contact_forces[0, env.tip_indices].cpu().tolist()})
result = {"envs": args.num_envs, "steps": 499, "drop_count": int(dropped.sum()),
          "invalid_count": int(invalid.sum()), "dof_names": env.dof_names,
          "trace": trace}
args.output.write_text(json.dumps(result, indent=2))
print("SMOKE_COMPLETE", {k:v for k,v in result.items() if k != "trace"}, flush=True)
