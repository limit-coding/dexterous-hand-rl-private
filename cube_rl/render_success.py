"""Render a verified successful evaluation episode with its recorded targets."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import mujoco
import numpy as np

from .scene import SceneConfig, build


def render(directory, lane, output):
    summary = json.loads((directory / "summary.json").read_text())
    trajectory = np.load(directory / "trajectory.npz")
    if summary["drops"][lane] or summary["goals"][lane] < 1:
        raise ValueError("Select an episode with a completed goal and no drop")
    if not trajectory["valid"][:, lane].all():
        raise ValueError("The selected trajectory must contain one uninterrupted episode")
    goals = trajectory["goal"][:, lane]
    switches = np.flatnonzero(np.abs(np.sum(goals[1:] * goals[:-1], axis=1)) < 0.9999) + 1
    if len(switches) != summary["goals"][lane]:
        raise ValueError("Recorded target changes do not match the success count")
    model = build(SceneConfig(**summary["config"]["scene"]))
    data = mujoco.MjData(model)
    target_data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, 480, 640)
    target_renderer = mujoco.Renderer(model, 200, 200)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0, 0.11, 0.26]
    camera.distance = 0.38
    camera.azimuth, camera.elevation = 125, -35
    target_camera = mujoco.MjvCamera()
    target_camera.distance = 0.17
    target_camera.azimuth, target_camera.elevation = 125, -35
    target_options = mujoco.MjvOption()
    target_options.geomgroup[1] = 0
    dt = float(trajectory["dt"])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + "_render.mp4")
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), 1 / (2 * dt), (840, 480))
    if not writer.isOpened():
        raise RuntimeError("Could not open video output")
    mode = summary["config"]["scene"]["control"]
    title = {"tendon7": "7-motor tendon approximation",
             "measured7": "7-action measured coupling",
             "independent15": "15 independent joints (virtual control)"}[mode]
    try:
        for frame in range(0, len(goals), 2):
            data.qpos[:] = trajectory["qpos"][frame, lane]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera)
            scene = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            completed = int(np.sum(switches <= frame))
            target_data.qpos[:] = data.qpos
            target_data.qpos[18:22] = goals[frame]
            mujoco.mj_forward(model, target_data)
            target_camera.lookat[:] = data.qpos[15:18]
            target_renderer.update_scene(target_data, target_camera, scene_option=target_options)
            target_image = cv2.cvtColor(target_renderer.render(), cv2.COLOR_RGB2BGR)
            actual = data.qpos[18:22] / np.linalg.norm(data.qpos[18:22])
            goal = goals[frame] / np.linalg.norm(goals[frame])
            error = float(np.degrees(2 * np.arccos(np.clip(abs(actual @ goal), 0, 1))))
            canvas = np.zeros((480, 840, 3), dtype=np.uint8)
            canvas[:, :640] = scene
            canvas[80:280, 640:] = target_image
            labels = [(title, (15, 27), (255, 255, 255)),
                      (f"Selected episode {lane + 1}    {frame * dt:.2f}s", (15, 53), (210, 210, 210)),
                      (f"Target {completed + 1}", (655, 60), (255, 255, 255)),
                      (f"Error {error:.1f} deg", (650, 315), (255, 255, 255)),
                      (f"Completed {completed}", (650, 350), (100, 240, 120) if completed else (255, 255, 255)),
                      ("No drop", (650, 385), (100, 240, 120))]
            for text, position, color in labels:
                cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            writer.write(canvas)
            if frame in (0, 250, 498):
                cv2.imwrite(str(output.with_name(f"{output.stem}_{frame:04d}.png")), canvas)
    finally:
        writer.release()
        renderer.close()
        target_renderer.close()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(temporary),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)], check=True)
    temporary.unlink()
    output.with_suffix(".json").write_text(json.dumps({"source": str(directory), "lane_zero_based": lane,
                                                      "completed_goals": summary["goals"][lane],
                                                      "completion_times_s": (switches * dt).tolist(),
                                                      "drop": False, "selection": "successful example"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("lane", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.directory, args.lane, args.output)
