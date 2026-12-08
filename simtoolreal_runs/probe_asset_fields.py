"""Isolate zero velocity limits and armature settings in a short PhysX probe."""
from isaacgym import gymapi
import argparse
import json
from pathlib import Path

from hydra import compose, initialize
from omegaconf import OmegaConf
import torch
from isaacgymenvs.tasks.gmh15_cube import GMH15Cube

parser = argparse.ArgumentParser()
parser.add_argument("--velocity", type=float, required=True)
parser.add_argument("--armature", type=float, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()


class AssetFieldProbe(GMH15Cube):
    def create_sim(self):
        super().create_sim()
        self.dof_props["velocity"].fill(args.velocity)
        self.dof_props["armature"].fill(args.armature)
        for env in self.envs:
            self.gym.set_actor_dof_properties(env, 0, self.dof_props)


torch.manual_seed(100)
with initialize(version_base="1.1", config_path="code/isaacgymenvs/cfg"):
    cfg = compose(config_name="config", overrides=[
        "task=GMH15Cube", "train=SimToolRealLSTMAsymmetricPPO", "task.env.numEnvs=4"])
env = AssetFieldProbe(OmegaConf.to_container(cfg.task, resolve=True), "cuda:0", "cuda:0", -1, True)
invalid = []
for _ in range(10):
    _, _, _, info = env.step(torch.zeros((4, 7), device="cuda:0"))
    invalid.append(int(info["invalid"].sum()))
result = {"velocity": args.velocity, "armature": args.armature,
          "envs": 4, "invalid_envs_per_step": invalid}
args.output.write_text(json.dumps(result, indent=2))
print("ASSET_PROBE_COMPLETE", result, flush=True)
