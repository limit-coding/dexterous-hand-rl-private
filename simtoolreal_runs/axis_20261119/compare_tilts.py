"""Summarize short, switched-axis trials; exclude first-step and post-drop transitions."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

root = Path(__file__).resolve().parent
rows = []
for tilt in (0, 5, 10, 15):
    folder = root if tilt in (0, 15) else root / str(tilt)
    with np.load(folder / "probe.npz") as trial:
        q = trial["quat"]
        valid = trial["valid"]
        command = trial["command"][1:]
        n = q.shape[1]
        orientations = Rotation.from_quat(q[..., [1, 2, 3, 0]].reshape(-1, 4))
        motion = (orientations[n:] * orientations[:-n].inv()).as_rotvec().reshape(-1, n, 3)
        motion *= (valid[1:] & valid[:-1])[..., None]
        turns = (motion * command).sum(axis=(0, 2)) / (2 * np.pi)
        groups = np.arange(n) % 5
        selected = (groups == 0) if tilt == 0 else (groups != 0)
        dropped = trial["drops"][selected]
        # Verify each episode gets both commands in the intended order.
        np.testing.assert_allclose(command[0,:,0], command[-1,:,0], atol=1e-6)
        np.testing.assert_allclose(command[0,:,1:], -command[-1,:,1:], atol=1e-6)
        response = []
        if tilt:
            for pos, neg, transverse in [(1, 2, 1), (3, 4, 2)]:
                for a, b, sign in [(0, 249, 1), (249, len(command), -1)]:
                    v = motion[a:b].sum(axis=0)
                    angle = np.rad2deg(np.arctan2(v[:, transverse], v[:, 0]))
                    # Half the separation between commands of opposite sign (degrees).
                    response.append(round(float(sign*(np.median(angle[groups==pos])-np.median(angle[groups==neg]))/2), 2))
        rows.append(dict(command_tilt_deg=tilt, n=int(selected.sum()), drops=int(dropped.sum()),
                         median_turns=float(np.median(turns[selected])),
                         full_turn_and_survive=int(((turns[selected]>=1) & ~dropped).sum()),
                         half_command_separation_response_Y_first_Y_second_Z_first_Z_second_deg=response))
(root / "tilt_results.json").write_text(json.dumps(rows, indent=2) + "\n")
for row in rows:
    print(row)
