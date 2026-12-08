"""Dynamic scene built from the project's vendor right-hand model.

The vendor file supplies geometry and inertias, but no identified transmission,
contact parameters, or servo dynamics. All added dynamics are hypotheses.
"""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from bare_hand_teleop.opt_retarget import FINGER_PATHS, THUMB_LIMITS_DEG

ROOT = Path(__file__).resolve().parents[1]
FINGERS = ("index", "middle", "ring", "pinky")
JOINTS = [f"right_thumb_joint_{i}" for i in range(3)] + [
    f"right_{finger}_joint_{i}" for finger in FINGERS for i in range(3)
]


@dataclass
class SceneConfig:
    control: str = "measured7"
    collision: str = "mesh"
    timestep: float = 0.001
    cube_edge: float = 0.054
    cube_mass: float = 0.120
    friction: float = 0.8
    kp: float = 5.0
    kv: float = 0.08
    torque_limit: float = 0.35
    dip_ratio: float = 0.9375


def build_spec(config: SceneConfig):
    if config.control not in ("measured7", "independent15", "tendon7"):
        raise ValueError(f"Unknown control mode {config.control}")
    if config.collision not in ("mesh", "box"):
        raise ValueError(f"Unknown collision mode {config.collision}")
    model_dir = ROOT / "vendor/yubi-pi_gmh15-sdk/models/right"
    root = ET.parse(model_dir / "hand.xml").getroot()
    root.find("compiler").set("meshdir", str(model_dir / "meshes"))
    ET.SubElement(root, "option", timestep=str(config.timestep),
                  integrator="implicitfast", iterations="50", cone="elliptic")
    defaults = ET.SubElement(root, "default")
    ET.SubElement(defaults, "joint", damping="0.02", armature="0.0001")
    world = root.find("worldbody")
    palm = world.find("body")
    palm.set("pos", "0 0 0.22")
    palm.set("quat", "0.7071067812 0.7071067812 0 0")
    for geom in palm.iter("geom"):
        geom.set("contype", "1")
        geom.set("conaffinity", "1")
        geom.set("friction", f"{config.friction} 0.005 0.0001")
        geom.set("condim", "4")
        geom.set("solref", "0.006 1")
        geom.set("name", geom.get("mesh") + "_collision")
    contacts = ET.SubElement(root, "contact")
    for finger in ("thumb", *FINGERS):
        ET.SubElement(contacts, "exclude", body1="right_palm_link",
                      body2=f"right_{finger}_link_0")
    # The three thumb limits reuse this project's measured hardware envelope.
    for joint in palm.iter("joint"):
        if "thumb" in joint.get("name"):
            index = int(joint.get("name")[-1])
            joint.set("range", " ".join(map(str, np.deg2rad(THUMB_LIMITS_DEG[index]))))
    actuators = ET.SubElement(root, "actuator")
    if config.control == "tendon7":
        tendons = ET.SubElement(root, "tendon")
        equalities = ET.SubElement(root, "equality")
        for finger in FINGERS:
            tendon = ET.SubElement(tendons, "fixed", name=finger)
            # Ratio from the earlier project's SDK-linearized transmission.
            ET.SubElement(tendon, "joint", joint=f"right_{finger}_joint_0", coef="1")
            ET.SubElement(tendon, "joint", joint=f"right_{finger}_joint_1", coef="0.312909029")
            ET.SubElement(equalities, "joint", joint1=f"right_{finger}_joint_2",
                          joint2=f"right_{finger}_joint_1",
                          polycoef=f"0 {config.dip_ratio} 0 0 0", solref="0.006 1")
            ET.SubElement(actuators, "position", name=finger, tendon=finger,
                          kp=str(config.kp), kv=str(config.kv), ctrllimited="true",
                          ctrlrange="0 1.841847", forcerange=f"-{config.torque_limit} {config.torque_limit}")
        driven = JOINTS[:3]
    else:
        driven = JOINTS
    ranges = {j.get("name"): j.get("range") for j in palm.iter("joint")}
    for name in driven:
        ET.SubElement(actuators, "position", name=name, joint=name,
                      kp=str(config.kp), kv=str(config.kv), ctrllimited="true",
                      ctrlrange=ranges[name], forcerange=f"-{config.torque_limit} {config.torque_limit}")
    cube = ET.SubElement(world, "body", name="cube", pos="0 0.13 0.26")
    ET.SubElement(cube, "freejoint", name="cube_free")
    half = config.cube_edge / 2
    ET.SubElement(cube, "geom", name="cube_collision", type="box",
                  size=f"{half} {half} {half}", mass=str(config.cube_mass),
                  friction=f"{config.friction} 0.005 0.0001", condim="4", rgba="0.2 0.25 0.3 1")
    colors = ("0.9 0.1 0.1 1", "1 0.5 0.05 1", "0.1 0.7 0.2 1",
              "0.1 0.3 0.9 1", "0.95 0.95 0.95 1", "0.95 0.85 0.05 1")
    for index, (axis, sign) in enumerate((a, s) for a in range(3) for s in (-1, 1)):
        pos = np.zeros(3)
        pos[axis] = sign * (half + 0.0001)
        size = np.full(3, half * 0.88)
        size[axis] = 0.0001
        ET.SubElement(cube, "geom", type="box", size=" ".join(map(str, size)),
                      pos=" ".join(map(str, pos)), mass="0", contype="0", conaffinity="0",
                      rgba=colors[index])
    ET.SubElement(world, "light", pos="0 -0.4 1", dir="0 0.3 -1")
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    if config.collision == "box":
        spec.compiler.fitaabb = True
        for geom in spec.geoms:
            if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
                geom.type = mujoco.mjtGeom.mjGEOM_BOX
    return spec


def build(config: SceneConfig):
    model = build_spec(config).compile()
    assert [model.joint(i).name for i in range(15)] == JOINTS
    return model


def measured_joints(closure):
    """Motor fractions [four fingers, three thumb] to 15 joint targets."""
    closure = np.asarray(closure)
    path = FINGER_PATHS["measured"]
    fingers = np.stack([np.interp(closure[:4], path[:, 0], path[:, i])
                        for i in (1, 2, 3)], axis=-1).ravel()
    thumb = closure[4:] * np.array(THUMB_LIMITS_DEG)[:, 1]
    return np.deg2rad(np.concatenate((thumb, fingers)))
