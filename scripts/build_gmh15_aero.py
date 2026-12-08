"""Prepare GMH15 hardware for the pinned Aero rotation environment."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from cube_rl.scene import FINGERS, JOINTS, SceneConfig, build_spec, measured_joints


def vector(values):
    return " ".join(map(str, values))


def build(output: Path, config: dict, *, collision: str, sim_dt: float,
          euler_armature: float | None = None):
    scene = SceneConfig(**(config["scene"] | {"collision": collision, "timestep": sim_dt}))
    spec = build_spec(scene)
    spec.compile()
    root = ET.fromstring(spec.to_xml())
    # The light default GMH15 actuator inertia requires implicit integration.
    # A separately validated effective rotor inertia permits Aero's Euler path.
    option = root.find("option")
    option.attrib.clear()
    use_euler = euler_armature is not None
    integrator = "Euler" if use_euler else "implicitfast"
    cone = "pyramidal" if use_euler or collision == "mesh" else "elliptic"
    option.attrib.update(timestep=str(sim_dt), integrator=integrator, cone=cone,
                         iterations="5", ls_iterations="8")
    if use_euler:
        ET.SubElement(option, "flag", eulerdamp="disable")
        root.find("default/joint").set("armature", str(euler_armature))
    for mesh in root.iter("mesh"):
        mesh.set("maxhullvert", "24")
    world = root.find("worldbody")
    palm = world.find("body[@name='right_palm_link']")
    translation = np.fromstring(palm.get("pos"), sep=" ")
    palm.set("pos", "0 0 0")
    cube = world.find("body[@name='cube']")
    xyz = np.asarray(config["cube_position"]) - translation
    cube.set("pos", vector(xyz))
    cube.find("joint").set("name", "cube_freejoint")
    cube_geom = cube.find("geom[@name='cube_collision']")
    cube_geom.attrib.update(name="cube", condim="3", conaffinity="3")
    if use_euler:
        cube_geom.set("solref", "0.02 1.5")
    for contact in palm.iter("geom"):
        contact.set("condim", "3")
        if use_euler:
            contact.set("solref", "0.02 1.5")
    ET.SubElement(world, "geom", name="floor", type="plane", size="1 1 .01", pos="0 0 -.25",
                  contype="2", conaffinity="2")
    ET.SubElement(world, "body", name="goal", mocap="true", pos="0 0 -1")

    # Express GMH15 actuator travel in the corresponding Aero actuator units.
    # The gear, servo gains and force limits scale together to preserve torques.
    aero_ranges = np.array([[.0617776, .107723], [.0621875, .1084], [.0616733, .10775],
                            [.0637823, .109504], [-.0254462, 1.77858],
                            [.026941, .0382787], [.0839985, .110133]])
    signs = np.array([-1, -1, -1, -1, 1, -1, -1])
    sensors = ET.SubElement(root, "sensor")
    sensor_names = ("len_if", "len_mf", "len_rf", "len_pf", "len_th_abd", "len_th1", "len_th2")
    gears = []
    actuators = root.find("actuator")
    for index, (motor, name) in enumerate(zip(actuators, sensor_names, strict=True)):
        raw_range = np.fromstring(motor.get("ctrlrange"), sep=" ")
        gear = signs[index] * np.ptp(aero_ranges[index]) / np.ptp(raw_range)
        gears.append(float(gear))
        motor.set("gear", str(gear))
        motor.set("ctrlrange", vector(np.sort(raw_range * gear)))
        limit = np.fromstring(motor.get("forcerange"), sep=" ")
        motor.set("forcerange", vector(limit / abs(gear)))
        gains = np.fromstring(motor.get("gainprm", f"{scene.kp}"), sep=" ")
        biases = np.fromstring(motor.get("biasprm", f"0 {-scene.kp} {-scene.kv}"), sep=" ")
        gains[0] /= gear ** 2
        biases[1:3] /= gear ** 2
        motor.set("gainprm", vector(gains))
        motor.set("biasprm", vector(biases))
        actuator_name = motor.get("name") or f"gmh15_motor_{index}"
        motor.set("name", actuator_name)
        ET.SubElement(sensors, "actuatorpos", name=name, actuator=actuator_name)

    ET.SubElement(sensors, "framepos", name="palm_position", objtype="body", objname="right_palm_link")
    for kind in ("pos", "quat", "linvel", "angvel"):
        name = {"pos": "position", "quat": "orientation"}.get(kind, kind)
        ET.SubElement(sensors, f"frame{kind}", name=f"cube_{name}", objtype="body", objname="cube")
    for digit, tip in zip((*FINGERS, "thumb"), ("if_tip", "mf_tip", "rf_tip", "pf_tip", "th_tip"), strict=True):
        contact = palm.find(f".//geom[@name='right_{digit}_tactile_link_0_collision']")
        contact.set("name", tip)
        ET.SubElement(sensors, "framepos", name=f"{tip}_position", objtype="geom", objname=tip,
                      reftype="body", refname="right_palm_link")

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    qpos = measured_joints(config["initial_closure"])
    qpos[5:15:3] = qpos[4:15:3] * scene.dip_ratio
    data = mujoco.MjData(model)
    data.qpos[:] = np.r_[qpos, xyz, [1, 0, 0, 0]]
    mujoco.mj_forward(model, data)
    keyframe = ET.SubElement(root, "keyframe")
    ET.SubElement(keyframe, "key", name="home", qpos=vector(data.qpos), ctrl=vector(data.actuator_length))
    output.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(output / "gmh15.xml", encoding="unicode")
    body_names = [body.get("name") for body in palm.iter("body")]
    metadata = {
        "joint_names": JOINTS, "hand_body_names": body_names, "cube_center": xyz.tolist(),
        "sim_dt": sim_dt, "collision": collision, "encoder_gear": gears,
        "solver": {"integrator": integrator, "cone": cone, "iterations": 5, "ls_iterations": 8},
        "euler_armature": euler_armature,
    }
    (output / "gmh15.json").write_text(json.dumps(metadata, indent=2) + "\n")
    verified = mujoco.MjModel.from_xml_path(str(output / "gmh15.xml"))
    assert verified.nu == 7 and verified.nq == 22 and verified.nmocap == 1
    print(json.dumps(metadata), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--collision", choices=["mesh", "box"], default="mesh")
    parser.add_argument("--sim-dt", type=float, default=0.01)
    parser.add_argument("--euler-armature", type=float, help="Effective rotor inertia for the Aero Euler solver")
    args = parser.parse_args()
    config = json.loads(Path("config/cube_rl/pilot.json").read_text())["env"]
    build(args.output.resolve(), config, collision=args.collision, sim_dt=args.sim_dt,
          euler_armature=args.euler_armature)


if __name__ == "__main__":
    main()
