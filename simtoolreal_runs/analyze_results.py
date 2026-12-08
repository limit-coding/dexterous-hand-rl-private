"""Summarize verified evaluations and plot the completed training experiments."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = {
    "7 inputs": "gmh_measured7_s0",
    "15 joints": "gmh_independent15_s0",
    "7 inputs, curriculum": "gmh_measured7_curriculum_matched_s0",
}
records = []
for label, name in RUNS.items():
    run = ROOT / name
    training = json.loads((run / "training_summary.json").read_text())
    final, = [item for item in training if item["selection"] == "final"]
    if final["epoch"] != 1000 or final["frame"] != 12288000:
        raise RuntimeError(f"Incomplete training budget in {name}")
    for selection in ("best", "final"):
        export = run / "export" / selection
        verification = json.loads((export / "verification.json").read_text())
        digest = hashlib.sha256((export / "model.pth").read_bytes()).hexdigest()
        if digest != verification["model_sha256"]:
            raise RuntimeError(f"Checkpoint transfer hash mismatch in {export}")
    for directory in sorted(run.glob("eval_*")):
        if not directory.is_dir():
            continue
        result = json.loads((directory / "summary.json").read_text())
        verification = json.loads((directory / "verification.json").read_text())
        if not verification["verified"]:
            raise RuntimeError(f"Unverified evaluation in {directory}")
        records.append({"run": name, "evaluation": directory.name,
                        **{key: result[key] for key in (
                            "policy_id", "success_count", "num_envs", "three_goal_count",
                            "drop_count", "invalid_count", "clipped_action_fraction",
                            "outward_command_at_limit_fraction")}})
(ROOT / "comparison.json").write_text(json.dumps(records, indent=2))

fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
colors = ["#276BB0", "#D07728", "#32866A"]
for (label, name), color in zip(RUNS.items(), colors):
    curves = json.loads((ROOT / name / "training_curves.json").read_text())
    if "curriculum" not in name:
        points = curves["rewards/step"]
        x = np.array([point["step"] for point in points]) / 1e6
        y = np.array([point["value"] for point in points])
        axes[0].plot(x, y, color=color, alpha=.2, lw=.7)
        axes[0].plot(x[24:], np.convolve(y, np.ones(25)/25, mode="valid"),
                     color=color, label=label)
    else:
        points = curves["scalars/tolerance_degrees/frame"]
        axes[1].plot([point["step"]/1e6 for point in points],
                     [point["value"] for point in points], color=color)
axes[0].set(title="Strict training", xlabel="Environment transitions (millions)",
            ylabel="Training reward (25-epoch mean)")
axes[0].legend(frameon=False)
axes[1].axhline(10, color="#666666", linestyle="--", label="Evaluation tolerance")
axes[1].set(title="Curriculum progress", xlabel="Environment transitions (millions)",
            ylabel="Training tolerance (degrees)", ylim=(0, 55))
axes[1].legend(frameon=False)
finals = [next(row for row in records if row["run"] == name and row["evaluation"] == "eval_final")
          for name in RUNS.values()]
values = [row["success_count"] / row["num_envs"] * 100 for row in finals]
bars = axes[2].bar(["7 inputs", "15 joints", "7 inputs\ncurriculum"], values, color=colors)
for bar, row in zip(bars, finals):
    axes[2].text(bar.get_x()+bar.get_width()/2, bar.get_height()+.4,
                 f'{row["success_count"]}/128', ha="center")
axes[2].set(title="Final checkpoint, strict evaluation", ylabel="Successful episodes (%)",
            ylim=(0, max(10, max(values)+3)))
for axis in axes:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=.18)
    axis.set_axisbelow(True)
fig.savefig(ROOT / "comparison.png", dpi=180)
plt.close(fig)
print(json.dumps(records, indent=2))
