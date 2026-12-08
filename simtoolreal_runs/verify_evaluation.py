"""Recompute strict successes from recorded trajectories before reporting them."""
import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
args = parser.parse_args()
summary = json.loads((args.directory / "summary.json").read_text())
trace = np.load(args.directory / "trajectory.npz")
valid, reached = trace["valid"], trace["reached"]
actual = trace["qpos"][..., 18:22]
dot = np.abs(np.sum(actual * trace["goal"], axis=-1))
error = 2 * np.arccos(np.clip(dot, 0, 1))
if not np.allclose(error[valid], trace["error"][valid], atol=2e-4):
    raise RuntimeError("Recorded angular error disagrees with quaternion poses")
if not np.array_equal((reached & valid).sum(axis=0), summary["goals"]):
    raise RuntimeError("Trajectory success count disagrees with summary")
if np.any(np.diff(valid.astype(int), axis=0) > 0):
    raise RuntimeError("An automatically reset episode was included in the first episode")
for frame, lane in np.argwhere(reached & valid):
    start = frame - 19
    if start < 0:
        raise RuntimeError("Success occurred before 20 control steps")
    segment = slice(start, frame+1)
    same_goal = np.abs(np.sum(trace["goal"][segment, lane] * trace["goal"][frame, lane], axis=-1))
    if not np.all(same_goal > .99999):
        raise RuntimeError("Success hold crossed a target change")
    if not (np.all(valid[segment, lane])
            and np.all(error[segment, lane] < np.deg2rad(10) + 2e-4)
            and np.all(trace["angular_speed"][segment, lane] < 1)):
        raise RuntimeError("Success lacks 20 consecutive valid, slow, near-target steps")
expected = int(np.sum((np.array(summary["goals"]) >= 1) & ~np.array(summary["drops"])))
if expected != summary["success_count"]:
    raise RuntimeError("No-drop success count disagrees with episode records")
result = {"verified": True, "verified_goal_events": int((reached & valid).sum()),
          "no_drop_successful_episodes": expected,
          "check": "Quaternion error, speed, 20-step hold, unchanged target, first-episode mask and summary counts"}
(args.directory / "verification.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result))
