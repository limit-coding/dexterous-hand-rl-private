"""Search vendor geometry for a multi-fingertip initial grasp, then simulate it."""
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from .scene import SceneConfig, build, measured_joints


def search(output, trials=12):
    model = build(SceneConfig())
    data = mujoco.MjData(model)
    cube = model.geom("cube_collision").id
    tip_ids = [model.geom(f"right_{f}_tactile_link_0_collision").id
               for f in ("thumb", "index", "middle", "ring", "pinky")]
    palm = model.geom("right_palm_link_collision").id
    others = [i for i in range(model.ngeom) if model.geom_contype[i] and i not in (cube, *tip_ids)]
    rng = np.random.default_rng(20261114)

    def distance(geom):
        return mujoco.mj_geomDistance(model, data, geom, cube, 1.0, None)

    def residual(x):
        data.qpos[:15] = measured_joints(x[:7])
        data.qpos[15:18] = x[7:]
        data.qpos[18:] = [1, 0, 0, 0]
        mujoco.mj_kinematics(model, data)
        return np.r_[[100 * (distance(i) + 0.0002) for i in tip_ids],
                     [100 * min(0, distance(i) + 0.0005) for i in others],
                     100 * min(0, distance(palm) - 0.008)]

    def simulate(x):
        mujoco.mj_resetData(model, data)
        data.qpos[:15] = measured_joints(x[:7])
        data.ctrl[:] = data.qpos[:15]
        data.qpos[15:18] = x[7:]
        data.qpos[18:] = [1, 0, 0, 0]
        rows = []
        for step in range(2000):
            mujoco.mj_step(model, data)
            if step % 100 == 99:
                touched = set()
                palm_contact = False
                for contact in data.contact:
                    if cube not in (contact.geom1, contact.geom2) or contact.efc_address < 0:
                        continue
                    other = contact.geom2 if contact.geom1 == cube else contact.geom1
                    if other in tip_ids:
                        touched.add(tip_ids.index(other))
                    palm_contact |= other == palm
                rows.append({"tips": sorted(touched), "palm": bool(palm_contact),
                             "position": data.qpos[15:18].tolist()})
        score = np.mean([len(row["tips"]) >= 2 and not row["palm"] and row["position"][2] > 0.25
                         for row in rows[5:]])
        return float(score), rows

    output.mkdir(parents=True, exist_ok=False)
    best = -1e9
    records = []
    for trial in range(trials):
        initial = np.r_[rng.uniform(0.55, 0.85, 4), rng.uniform(0.3, 0.85, 3), [0.008, 0.105, 0.277]]
        fit = least_squares(residual, initial, bounds=(np.r_[[0.01] * 7, [-0.02, 0.07, 0.255]],
                                                       np.r_[[0.99] * 7, [0.035, 0.15, 0.32]]),
                            max_nfev=160, ftol=1e-6, xtol=1e-6, gtol=1e-6)
        fraction, samples = simulate(fit.x)
        row = {"trial": trial, "cost": fit.cost, "multi_tip_no_palm_fraction": fraction,
               "closure": fit.x[:7].tolist(), "cube_position": fit.x[7:].tolist(), "samples": samples}
        records.append(row)
        print(trial, fit.cost, fraction, samples[-1], flush=True)
        score = fraction - 0.01 * fit.cost
        if score > best:
            best = score
            (output / "best.json").write_text(json.dumps(row, indent=2))
    (output / "trials.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    search(Path("runs/cube_rl/grasp_search"))
