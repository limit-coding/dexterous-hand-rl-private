"""Verify finished runs and export compact inference checkpoints and curves."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
args = parser.parse_args()
if not (args.run / "DONE").exists():
    raise RuntimeError("Training completion marker is missing")
experiments = [path for path in (args.run / "runs").iterdir()
               if (path / "config.yaml").is_file() and (path / "nn").is_dir()]
if len(experiments) != 1:
    raise RuntimeError(f"Expected one training experiment, found {experiments}")
experiment = experiments[0]
checkpoints = list((experiment / "nn").glob("*.pth"))
periodic = [p for p in checkpoints if re.search(r"_ep_(\d+)_", p.name)]
final = max(periodic, key=lambda p: int(re.search(r"_ep_(\d+)_", p.name).group(1)))
best, = [p for p in checkpoints if not re.search(r"_ep_(\d+)_", p.name)]
records = []
for label, source in (("best", best), ("final", final)):
    checkpoint = torch.load(source, map_location="cpu")
    state = checkpoint[0] if 0 in checkpoint else checkpoint
    for group in ("model", "assymetric_vf_nets"):
        if not all(torch.isfinite(v).all() for v in state[group].values()):
            raise RuntimeError(f"Non-finite tensor in {source}, {group}")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = args.run / "export" / label
    destination.mkdir(parents=True, exist_ok=True)
    exported = {"model": state["model"], "epoch": int(state["epoch"]),
                "frame": int(state["frame"]), "source_sha256": source_hash}
    if "running_mean_std" in state:
        exported["running_mean_std"] = state["running_mean_std"]
    torch.save(exported, destination / "model.pth")
    restored = torch.load(destination / "model.pth", map_location="cpu")
    if not all(torch.equal(v, restored["model"][k]) for k,v in state["model"].items()):
        raise RuntimeError("Inference export changed a model tensor")
    shutil.copy2(experiment / "config.yaml", destination / "config.yaml")
    optimizer = state["optimizer"]["state"]
    env_state = state.get("env_state") or {}
    record = {
        "selection": label, "source": str(source), "source_sha256": source_hash,
        "model_sha256": hashlib.sha256((destination / "model.pth").read_bytes()).hexdigest(),
        "epoch": int(state["epoch"]), "frame": int(state["frame"]),
        "all_model_and_critic_tensors_finite": True,
        "optimizer_max_step": max(float(v.get("step", 0)) for v in optimizer.values()),
        "optimizer_nonzero_moments": sum(bool(torch.count_nonzero(v["exp_avg"]))
                                         for v in optimizer.values() if "exp_avg" in v),
        "last_learning_rate": state["optimizer"]["param_groups"][0]["lr"],
        "training_tolerance_radians": env_state.get("success_tolerance"),
    }
    (destination / "verification.json").write_text(json.dumps(record, indent=2))
    records.append(record)
event = EventAccumulator(str(experiment / "summaries"), size_guidance={"scalars": 0})
event.Reload()
requested = ["rewards/step", "episode_lengths/step", "successes/frame", "info/last_lr",
             "losses/a_loss", "losses/c_loss", "scalars/tolerance_degrees/frame"]
curves = {tag: [{"step": row.step, "value": row.value} for row in event.Scalars(tag)]
          for tag in requested if tag in event.Tags()["scalars"]}
(args.run / "training_curves.json").write_text(json.dumps(curves))
(args.run / "training_summary.json").write_text(json.dumps(records, indent=2))
print("EXPORT_COMPLETE", json.dumps(records), flush=True)
