"""Render recorded Isaac Gym state poses, with no simulation or interpolation."""
import ast
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
output = ROOT / "simtoolreal_runs/official_mallet_v2"
cache = output / "render_assets"
cache.mkdir(exist_ok=True)
robot_path = ROOT / "simtoolreal/assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf"
robot = ET.parse(robot_path).getroot()
for link in robot.findall("link"):
    for collision in link.findall("collision"):
        link.remove(collision)
converted = {}
for mesh in robot.iter("mesh"):
    source = (robot_path.parent / mesh.get("filename")).resolve()
    if source not in converted:
        destination = cache / f"mesh_{len(converted)}.obj"
        if not destination.exists():
            trimesh.load(str(source), force="mesh").export(str(destination))
        converted[source] = destination
    mesh.set("filename", str(converted[source]))
mujoco_tag = ET.SubElement(robot, "mujoco")
ET.SubElement(mujoco_tag, "compiler", discardvisual="false", fusestatic="false", balanceinertia="true")
spec = mujoco.MjSpec.from_string(ET.tostring(robot, encoding="unicode"))
spec.body("iiwa14_link_0").pos = [0, .8, 0]
tool_path = ROOT / "simtoolreal/assets/urdf/dextoolbench/hammer/mallet_hammer/mallet_hammer.obj"
spec.add_mesh(name="mallet", file=str(tool_path))
for name, color in (("tool", [.65, .43, .22, 1]), ("target", [.2, .9, .4, .22])):
    body = spec.worldbody.add_body(name=name, mocap=True)
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="mallet", rgba=color,
                  contype=0, conaffinity=0)
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.4, .35, .15],
                        pos=[0, 0, .38], rgba=[.35, .4, .46, 1])
spec.worldbody.add_light(pos=[0, -1, 2], dir=[0, .4, -1])
model = spec.compile()
model.vis.global_.offwidth = 800
model.vis.global_.offheight = 540
data = mujoco.MjData(model)
names_source = ast.parse((ROOT / "simtoolreal/isaacgymenvs/utils/observation_action_utils_sharpa.py").read_text())
joint_names = next(ast.literal_eval(node.value) for node in names_source.body
                   if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "JOINT_NAMES_ISAACGYM" for t in node.targets))
qpos_indices = [model.joint(name).qposadr[0] for name in joint_names]
trajectory = json.loads((output / "trajectory.json").read_text())
renderer = mujoco.Renderer(model, 540, 800)
camera = mujoco.MjvCamera()
camera.lookat[:] = [0, .22, .75]
camera.distance = 1.55
camera.azimuth, camera.elevation = 100, -22
temporary = output / "official_mallet_render.mp4"
writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), 30, (800, 540))
if not writer.isOpened():
    raise RuntimeError("Video encoder did not open")
for index in range(0, len(trajectory), 2):
    frame = trajectory[index]
    data.qpos[qpos_indices] = frame["joint_pos"]
    for body_index, key in enumerate(("object_pose", "goal_pose")):
        pose = np.array(frame[key])
        data.mocap_pos[body_index] = pose[:3]
        data.mocap_quat[body_index] = pose[[6, 3, 4, 5]]
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera)
    pixels = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
    cv2.putText(pixels, "SimToolReal official checkpoint | Isaac Gym rollout", (15, 26),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(pixels, f"Mallet swing-down   {index/60:.2f}s   Goals {frame['successes']}/36", (15, 51),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (245, 245, 245), 1, cv2.LINE_AA)
    writer.write(pixels)
    if index == 400:
        cv2.imwrite(str(output / "preview.png"), pixels)
writer.release()
renderer.close()
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(temporary), "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output / "official_mallet.mp4")], check=True)
temporary.unlink()
