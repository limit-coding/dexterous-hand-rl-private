"""Render recorded PhysX poses using the matching vendor visual model."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import mujoco
import numpy as np
from cube_rl.scene import SceneConfig, build

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
parser.add_argument("--lane", type=int)
args = parser.parse_args()
summary = json.loads((args.directory / "summary.json").read_text())
trajectory = np.load(args.directory / "trajectory.npz")
score = np.array(summary["goals"], float) - 100 * np.array(summary["drops"])
lane = int(np.argmax(score)) if args.lane is None else args.lane
frames = np.flatnonzero(trajectory["valid"][:, lane])
model = build(SceneConfig(control=summary["control"]))
data, target_data = mujoco.MjData(model), mujoco.MjData(model)
renderer = mujoco.Renderer(model, 480, 640)
target_renderer = mujoco.Renderer(model, 200, 200)
camera, target_camera = mujoco.MjvCamera(), mujoco.MjvCamera()
camera.lookat[:] = [0, .11, .26]
camera.distance, camera.azimuth, camera.elevation = .38, 125, -35
target_camera.distance, target_camera.azimuth, target_camera.elevation = .17, 125, -35
target_options = mujoco.MjvOption()
target_options.geomgroup[1] = 0
temporary = args.directory / "example_render.mp4"
writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), 25, (840, 480))
if not writer.isOpened():
    raise RuntimeError("Video encoder did not open")
completed = np.cumsum(trajectory["reached"][:, lane])
title = "7-input measured closure" if summary["control"] == "measured7" else "15 independent joints (virtual)"
for frame in frames[::2]:
    data.qpos[:] = trajectory["qpos"][frame, lane]
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera)
    image = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
    target_data.qpos[:] = data.qpos
    target_data.qpos[18:22] = trajectory["goal"][frame, lane]
    target_camera.lookat[:] = data.qpos[15:18]
    mujoco.mj_forward(model, target_data)
    target_renderer.update_scene(target_data, target_camera, scene_option=target_options)
    target = cv2.cvtColor(target_renderer.render(), cv2.COLOR_RGB2BGR)
    canvas = np.zeros((480, 840, 3), np.uint8)
    canvas[:, :640] = image
    canvas[80:280, 640:] = target
    labels = [
        ("GMH15 / SimToolReal SAPG / PhysX", (15, 25)),
        (title, (15, 50)),
        (f"Selected episode {lane+1}   {(frame+1)*.02:.2f}s", (15, 75)),
        ("Target", (655, 60)),
        (f"Error {np.rad2deg(trajectory['error'][frame,lane]):.1f} deg", (648, 310)),
        (f"Speed {trajectory['angular_speed'][frame,lane]:.2f} rad/s", (648, 340)),
        (f"Completed {completed[frame]}", (648, 370)),
    ]
    for text, position in labels:
        cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, .48,
                    (245, 245, 245), 1, cv2.LINE_AA)
    writer.write(canvas)
    if frame in (0, frames[len(frames)//2] // 2 * 2, frames[-1] // 2 * 2):
        cv2.imwrite(str(args.directory / f"preview_{frame:04d}.png"), canvas)
writer.release()
renderer.close()
target_renderer.close()
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(temporary), "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.directory / "example.mp4")], check=True)
temporary.unlink()
(args.directory / "example.json").write_text(json.dumps({
    "lane_zero_based": lane, "completed_goals": summary["goals"][lane],
    "drop": summary["drops"][lane], "selection": "highest goal count among surviving episodes",
    "rendering": "Recorded PhysX joint/object poses, rendered with vendor MuJoCo visual geometry",
}, indent=2))
