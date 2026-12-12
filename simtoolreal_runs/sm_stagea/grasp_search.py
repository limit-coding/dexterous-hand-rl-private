"""Search a stable finger grasp of the 54 mm / 120 g cube for the Dex-SuperMimic GMH15 model.

Same hand MJCF, tendon actuators and cube contact parameters as the gmh15-reorient task.
For each mount orientation, cube position (mount frame) and closure level: start with
open fingers, close them to the motor target with gravity off for 0.6 s, then enable
gravity for 2.5 s. A candidate is kept when the cube stays within 1 cm of where gravity
was switched on and ends nearly still. A second run with the cube shifted 3 mm checks
robustness. Results are written as JSON sorted by score.
"""
import argparse
import json
import itertools
from multiprocessing import Pool

import mujoco
import numpy as np

from dex_supermimic.assets.gmh15 import get_spec, TENDONS

# Mount-frame axes: +Y palm normal, -Z finger direction, -X thumb side.
# Each entry gives the world direction of the palm normal and of the fingers.
ORIENTATIONS = {
    "palm_up": ((0, 0, 1), (1, 0, 0)),
    "side_thumb_down": ((1, 0, 0), (0, -1, 0)),
    "side_thumb_up": ((1, 0, 0), (0, 1, 0)),
    "fingers_up": ((1, 0, 0), (0, 0, 1)),
    "tilt45_thumb_down": ((np.sqrt(.5), 0, np.sqrt(.5)), (0, -1, 0)),
}
ROOT_POS = np.array([0.0, 0.0, 0.5])


def mount_quat(normal, fingers):
    y = np.asarray(normal, float); z = -np.asarray(fingers, float)
    x = np.cross(y, z)
    rot = np.stack([x, y, z], 1)  # columns: mount axes in world
    q = np.zeros(4); mujoco.mju_mat2Quat(q, rot.flatten()); return q, rot


def build(orientation):
    spec = get_spec()
    q, rot = mount_quat(*ORIENTATIONS[orientation])
    mount = spec.worldbody.first_body()
    mount.pos = ROOT_POS; mount.quat = q
    cube = spec.worldbody.add_body(name="cube")
    cube.add_freejoint(name="cube_freejoint")
    # The hand XML disables inertiafromgeom, so the cube's inertial is explicit.
    cube.mass, cube.inertia = .12, [.12 * .054 ** 2 / 6] * 3
    cube.explicitinertial = True
    geom = cube.add_geom()
    geom.name, geom.type, geom.size = "cube", mujoco.mjtGeom.mjGEOM_BOX, [.027] * 3
    geom.density = .12 / .054 ** 3
    geom.friction, geom.condim, geom.conaffinity = [.3, .005, .0001], 3, 2
    geom.solref, geom.solimp = [.015, 1.0], [.85, .85, .001, .5, 2]
    spec.option.timestep = 0.001
    spec.option.iterations = 10
    spec.option.ls_iterations = 20
    return spec.compile(), rot


_cache = {}


def run(args):
    orientation, pos_mount, closure, thumb = args
    if orientation not in _cache:
        _cache[orientation] = build(orientation)
    m, rot = _cache[orientation]
    d = mujoco.MjData(m)
    hand_joints = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    cube_body = m.body("cube").id
    cube_qadr = m.jnt_qposadr[m.joint("cube_freejoint").id]
    tendon_ids = [m.tendon(t).id for t in TENDONS]
    # Full-closure tendon length per motor (from joint upper limits).
    d.qpos[[m.jnt_qposadr[j] for j in hand_joints]] = m.jnt_range[hand_joints, 1]
    mujoco.mj_forward(m, d)
    full = d.ten_length[tendon_ids].copy()
    results = []
    for shift in (0.0, 0.003):
        mujoco.mj_resetData(m, d)
        p = ROOT_POS + rot @ (np.asarray(pos_mount) + np.array([shift, shift, 0]))
        d.qpos[cube_qadr:cube_qadr+3] = p
        d.qpos[cube_qadr+3:cube_qadr+7] = mount_quat(*ORIENTATIONS[orientation])[0]
        mujoco.mj_forward(m, d)
        if any(d.contact[i].dist < -0.002 for i in range(d.ncon)):
            return None
        ctrl = full * closure
        ctrl[4:] = full[4:] * thumb
        d.ctrl[:] = ctrl
        gravity = m.opt.gravity.copy(); m.opt.gravity[:] = 0
        for _ in range(600):
            mujoco.mj_step(m, d)
        m.opt.gravity[:] = gravity
        start = d.xpos[cube_body].copy()
        for _ in range(2500):
            mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            return None
        moved = float(np.linalg.norm(d.xpos[cube_body] - start))
        speed = float(np.linalg.norm(d.cvel[cube_body]))
        touching = set()
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if cube_body in (b1, b2):
                other = b2 if b1 == cube_body else b1
                touching.add(m.body(other).name)
        results.append(dict(moved=moved, speed=speed, touching=sorted(touching),
                            qpos=d.qpos[[m.jnt_qposadr[j] for j in hand_joints]].tolist(),
                            cube_pos_mount=(rot.T @ (d.xpos[cube_body] - ROOT_POS)).tolist(),
                            cube_quat_world=d.xquat[cube_body].tolist()))
    a, b = results
    ok = all(r["moved"] < 0.01 and r["speed"] < 0.05 for r in results)
    fingers = {n.split("_")[1] for n in a["touching"] if "finger" in n}
    palm = any("palm" in n for n in a["touching"])
    score = ok * (len(fingers) + ("finger1" in fingers) * 2 - palm * 3 - 10 * a["moved"])
    return dict(orientation=orientation, pos_mount=list(pos_mount), closure=closure, thumb=thumb,
                ok=ok, score=score, fingers=sorted(fingers), palm=palm, base=a, shifted=b)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=32)
    args = ap.parse_args()
    xs = np.arange(-0.07, 0.021, 0.015); ys = np.arange(0.03, 0.091, 0.015); zs = np.arange(-0.20, -0.079, 0.02)
    jobs = [(o, (round(x, 3), round(y, 3), round(z, 3)), c, t)
            for o in ORIENTATIONS for x, y, z in itertools.product(xs, ys, zs)
            for c, t in ((0.6, 0.6), (0.8, 0.8), (1.0, 1.0), (0.8, 0.5))]
    print("jobs", len(jobs), flush=True)
    with Pool(args.procs) as pool:
        out = [r for r in pool.imap_unordered(run, jobs, chunksize=8) if r is not None]
    out.sort(key=lambda r: -r["score"])
    json.dump(out, open(args.out, "w"))
    for o in ORIENTATIONS:
        rs = [r for r in out if r["orientation"] == o]
        good = [r for r in rs if r["ok"]]
        print(o, "tested", len(rs), "held", len(good), "best",
              json.dumps({k: good[0][k] for k in ("pos_mount", "closure", "thumb", "fingers", "palm", "score")}) if good else None)
