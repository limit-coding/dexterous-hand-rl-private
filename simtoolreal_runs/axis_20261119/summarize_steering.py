"""Measure actual spin direction from world-frame quaternion increments in each phase."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation

base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
trace = np.load(base / "probe.npz")
q = trace["quat"]
valid = trace["valid"]
dt = float(trace["dt"])
steps, lanes, _ = q.shape
rot = Rotation.from_quat(q[..., [1, 2, 3, 0]].reshape(-1, 4))
increments = (rot[lanes:] * rot[:-lanes].inv()).as_rotvec().reshape(steps - 1, lanes, 3)
increments = np.where((valid[1:] & valid[:-1])[..., None], increments, 0)
groups = ["straight", "toward_Y_then_away", "away_from_Y_then_toward",
          "toward_Z_then_away", "away_from_Z_then_toward"]
rows = []
for group, label in enumerate(groups):
    selection = np.arange(lanes) % 5 == group
    transverse = 1 if group <= 2 else 2
    row = {"group": label, "n": int(selection.sum()), "drops": int(trace["drops"][selection].sum())}
    if "target" in trace:
        targets = trace["target"][:, selection]
        v = valid[:, selection]
        row["mean_abs_target_step"] = float(np.abs(np.diff(targets,axis=0))[v[1:] & v[:-1]].mean())
        row["mean_abs_target_second_diff"] = float(np.abs(np.diff(targets,n=2,axis=0))[v[2:] & v[1:-1] & v[:-2]].mean())
    phases = []
    aligned = []
    for start, end in [(1, 250), (250, steps)]:
        vector = increments[start-1:end-1, selection].sum(axis=0)
        commands = trace["command"][start:end, selection]
        np.testing.assert_allclose(commands, np.broadcast_to(commands[0, :1], commands.shape), atol=1e-6)
        command = commands[0, 0]
        magnitude = np.linalg.norm(vector, axis=1)
        theta = np.rad2deg(np.arctan2(vector[:, transverse], vector[:, 0]))
        reference = np.rad2deg(np.arctan2(command[transverse], command[0]))
        error = np.rad2deg(np.arccos(np.clip((vector @ command) / np.maximum(magnitude, 1e-12), -1, 1)))
        # Require a nontrivial rotation in each half when scoring command following.
        tracked = (error <= 7.5) & (magnitude >= np.pi)
        phases.append({"command_deg": round(float(reference), 2), "median_measured_tilt_deg": round(float(np.median(theta)), 2),
                       "median_3d_error_deg": round(float(np.median(error)), 2),
                       "median_turns_along_command": round(float(np.median(vector @ command)/(2*np.pi)), 3)})
        aligned.append(tracked)
    row["phases"] = phases
    row["both_phases_within_7p5deg_half_turn_and_survived"] = int((aligned[0] & aligned[1] & ~trace["drops"][selection]).sum())
    rows.append(row)
(base / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
for row in rows:
    print(row)
