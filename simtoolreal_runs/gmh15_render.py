"""Render recorded GMH15 cube trajectories (from Isaac Gym) with MuJoCo, kinematic replay only.

Input npz: qpos (T, N, 22) = 15 canonical joints (thumb, index, middle, ring, pinky x 3),
cube xyz, cube quat wxyz; optional goal (T, N, 4, wxyz) and error (T, N, rad).
The hand is mounted as in GMH15Cube: palm at z=0.22, rotated 90 deg about world X.
A translucent goal cube is drawn beside the real cube; the tile border turns green
while the orientation error is below --tolerance.
"""
import argparse
import re
import subprocess
from pathlib import Path

import mujoco
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--urdf", type=Path, required=True)
parser.add_argument("--trace", type=Path, required=True)
parser.add_argument("--envs", default="0,1,2,3", help="up to 4 env indices for a 2x2 grid")
parser.add_argument("--labels", default="")
parser.add_argument("--steps", type=int, default=None)
parser.add_argument("--stride", type=int, default=1, help="render every k-th recorded step")
parser.add_argument("--fps", type=float, default=50)
parser.add_argument("--tolerance", type=float, default=5, help="deg")
parser.add_argument("--width", type=int, default=480)
parser.add_argument("--height", type=int, default=360)
parser.add_argument("--distance", type=float, default=0.32)
parser.add_argument("--azimuth", type=float, default=200)
parser.add_argument("--elevation", type=float, default=-25)
parser.add_argument("--goal-offset", default="0,0.09,0", help="m; where the goal ghost is drawn relative to the start cube position")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

CANONICAL = [f"right_thumb_joint_{i}" for i in range(3)] + [
    f"right_{f}_joint_{i}" for f in ("index", "middle", "ring", "pinky") for i in range(3)]

# URDF -> MJCF text, then wrap the (world-fused) palm in a mounted body and add scene objects.
hand = mujoco.MjModel.from_xml_path(str(args.urdf))
tmp = Path("/tmp/gmh15_render_base.xml")
mujoco.mj_saveLastXML(str(tmp), hand)
xml = tmp.read_text()
xml = xml.replace('<compiler angle="radian"/>',
                  f'<compiler angle="radian" meshdir="{args.urdf.parent}"/>')
s2 = np.sqrt(.5)
body = re.search(r"<worldbody>(.*)</worldbody>", xml, re.S).group(1)
cube_tex = ('<texture name="grid" type="2d" builtin="checker" rgb1=".2 .3 .4" rgb2=".3 .4 .5" '
            'width="300" height="300" mark="edge" markrgb=".2 .3 .4"/>'
            '<material name="grid" texture="grid" texrepeat="8 8" reflectance=".1"/>')
xml = xml.replace("<asset>", "<asset>" + cube_tex, 1)
faces = [(".9 .2 .2", " .027 0 0"), (".2 .7 .2", "-.027 0 0"), (".2 .3 .9", "0  .027 0"),
         (".95 .8 .1", "0 -.027 0"), (".9 .9 .9", "0 0  .027"), (".9 .4 .1", "0 0 -.027")]


def cube_geoms(alpha, prefix):
    out = [f'<geom name="{prefix}core" type="box" size=".0265 .0265 .0265" rgba=".15 .15 .15 {alpha}" contype="0" conaffinity="0"/>']
    for k, (rgb, pos) in enumerate(faces):
        size = ".001 .022 .022" if k < 2 else (".022 .001 .022" if k < 4 else ".022 .022 .001")
        out.append(f'<geom name="{prefix}f{k}" type="box" pos="{pos}" size="{size}" rgba="{rgb} {alpha}" contype="0" conaffinity="0"/>')
    return "".join(out)


world = (
    '<light pos="0 -.3 .8" dir="0 .3 -1" diffuse=".8 .8 .8"/>'
    '<light pos=".3 .3 .6" dir="-.3 -.3 -1" diffuse=".4 .4 .4"/>'
    '<geom name="floor" type="plane" size="1 1 .01" material="grid"/>'
    f'<body name="mount" pos="0 0 .22" quat="{s2} {s2} 0 0">{body}</body>'
    f'<body name="cube"><freejoint/>{cube_geoms(1, "c")}</body>'
    f'<body name="goal" mocap="true">{cube_geoms(.35, "g")}</body>'
)
xml = re.sub(r"<worldbody>.*</worldbody>", f"<worldbody>{world}</worldbody>", xml, flags=re.S)
xml = xml.replace("<mujoco ", '<mujoco ', 1)
xml = xml.replace("</mujoco>", '<visual><global offwidth="1920" offheight="1440"/></visual></mujoco>')
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
qadr = np.array([model.jnt_qposadr[model.joint(n).id] for n in CANONICAL])
cube_adr = model.jnt_qposadr[model.joint(model.body("cube").jntadr[0]).id]
goal_mocap = model.body("goal").mocapid[0]

trace = np.load(args.trace)
qpos = trace["qpos"]
goal = trace["goal"] if "goal" in trace.files else None
error = trace["error"] if "error" in trace.files else None
envs = [int(e) for e in args.envs.split(",")]
T = qpos.shape[0] if args.steps is None else min(args.steps, qpos.shape[0])
offset = np.array([float(v) for v in args.goal_offset.split(",")])
start_cube = qpos[0, envs, 15:18]

renderer = mujoco.Renderer(model, height=args.height, width=args.width)
cam = mujoco.MjvCamera()
cam.distance, cam.azimuth, cam.elevation = args.distance, args.azimuth, args.elevation
tol = np.deg2rad(args.tolerance)
ncol = 2 if len(envs) > 1 else 1
nrow = (len(envs) + 1) // 2 if len(envs) > 1 else 1
H, Wd = nrow * args.height, ncol * args.width
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                       "-s", f"{Wd}x{H}", "-r", str(args.fps / args.stride), "-i", "-",
                       "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "20", str(args.output)],
                      stdin=subprocess.PIPE)
for t in range(0, T, args.stride):
    tiles = []
    for j, e in enumerate(envs):
        data.qpos[qadr] = qpos[t, e, :15]
        data.qpos[cube_adr:cube_adr+7] = qpos[t, e, 15:22]
        if goal is not None:
            data.mocap_pos[goal_mocap] = start_cube[j] + offset
            data.mocap_quat[goal_mocap] = goal[t, e]
        else:
            data.mocap_pos[goal_mocap] = (0, 0, -1)
        mujoco.mj_forward(model, data)
        cam.lookat[:] = start_cube[j] + offset / 2
        renderer.update_scene(data, camera=cam)
        img = renderer.render().copy()
        if error is not None:
            ok = error[t, e] < tol
            colour = (40, 200, 80) if ok else (200, 200, 200)
            img[:6], img[-6:], img[:, :6], img[:, -6:] = colour, colour, colour, colour
            # error bar on top: full width = 30 deg
            frac = float(np.clip(error[t, e] / np.deg2rad(30), 0, 1))
            img[8:16, 8:8 + int(frac * (args.width - 16))] = (220, 60, 60)
            img[6:18, 8 + int(tol / np.deg2rad(30) * (args.width - 16))] = (0, 0, 0)
        tiles.append(img)
    while len(tiles) < nrow * ncol:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r*ncol:(r+1)*ncol]) for r in range(nrow)]
    frame = np.vstack(rows)
    ff.stdin.write(frame.tobytes())
ff.stdin.close()
ff.wait()
print("RENDERED", args.output, "frames", len(range(0, T, args.stride)), flush=True)
