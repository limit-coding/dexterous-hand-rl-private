"""Prepare vendor GMH15 assets and measured unloaded closure mapping."""
import json
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from bare_hand_teleop.opt_retarget import FINGER_PATHS, THUMB_LIMITS_DEG

root = Path(__file__).resolve().parents[1]
source = root / "vendor/yubi-pi_gmh15-sdk/models/right/meshes"
destination = root / "simtoolreal/assets/gmh15"
destination.mkdir(exist_ok=True)
robot = ET.parse(source / "DexH15_right_urdf.urdf")
for mesh in robot.iter("mesh"):
    name = Path(mesh.get("filename")).name
    shutil.copy2(source / name, destination / name)
    mesh.set("filename", name)
for joint in robot.iter("joint"):
    name = joint.get("name")
    if joint.get("type") == "revolute":
        joint.find("limit").set("effort", "0.35")
        joint.find("limit").set("velocity", "20")
    if name.startswith("right_thumb_joint_"):
        low, high = np.deg2rad(THUMB_LIMITS_DEG[int(name[-1])])
        joint.find("limit").set("lower", str(low))
        joint.find("limit").set("upper", str(high))
robot.write(destination / "gmh15.urdf", encoding="unicode", xml_declaration=True)
pilot = json.loads((root / "config/cube_rl/pilot.json").read_text())["env"]
(destination / "control.json").write_text(json.dumps({
    "finger_path_degrees": FINGER_PATHS["measured"].tolist(),
    "initial_closure": pilot["initial_closure"],
    "cube_position": pilot["cube_position"],
    "description": "Measured unloaded 7-input closure mapped to 15 position servos. Loaded tendon dynamics are unidentified.",
}, indent=2))
