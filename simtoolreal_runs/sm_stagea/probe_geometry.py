"""Print GMH15 (Dex-SuperMimic MJCF) geometry in the mount frame: tips, palm, joint ranges, tendons."""
import mujoco, numpy as np
from dex_supermimic.assets.gmh15 import get_spec, TENDONS, DEFAULT_JOINTS
spec = get_spec()
m = spec.compile(); d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
print("nq", m.nq, "nu", m.nu, "ntendon", m.ntendon, "neq", m.neq)
for j in range(m.njnt):
    print("joint", m.joint(j).name, np.round(m.jnt_range[j], 3))
for a in range(m.nu):
    print("act", m.actuator(a).name, "ctrlrange", np.round(m.actuator_ctrlrange[a], 4), "gain", m.actuator_gainprm[a, 0])
for name in ["left_palm_link"] + [f"left_finger{i}_tip_sensor" for i in range(1, 6)]:
    print(name, np.round(d.body(name).xpos, 4))
lo, hi = m.jnt_range[:, 0], m.jnt_range[:, 1]
for c in (0.0, 0.5, 1.0):
    d.qpos[:] = lo + c * (hi - lo); mujoco.mj_forward(m, d)
    print("closure", c, {i: np.round(d.body(f"left_finger{i}_tip_sensor").xpos, 3).tolist() for i in range(1, 6)})
    print("  tendon lengths", np.round(d.ten_length[[m.tendon(t).id for t in TENDONS]], 4))
