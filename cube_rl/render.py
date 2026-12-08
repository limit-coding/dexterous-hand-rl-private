"""Render the first four recorded evaluation lanes, including their failures."""
import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from .scene import SceneConfig, build


def render(directory):
    summary = json.loads((directory / "summary.json").read_text())
    trajectory = np.load(directory / "trajectory.npz")
    model = build(SceneConfig(**summary["config"]["scene"]))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, 360, 480)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0, 0.11, 0.25]
    camera.distance = 0.38
    camera.azimuth = 125
    camera.elevation = -35
    video = cv2.VideoWriter(str(directory / "first_four.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                            25, (960, 720))
    if not video.isOpened():
        raise RuntimeError("Could not open video output")
    last_valid = np.zeros(4, dtype=int)
    try:
        for time_index in range(0, len(trajectory["qpos"]), 2):
            panels = []
            for lane in range(4):
                if trajectory["valid"][time_index, lane]:
                    last_valid[lane] = time_index
                frame = last_valid[lane]
                data.qpos[:] = trajectory["qpos"][frame, lane]
                data.qvel[:] = 0
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera)
                panel = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                label = f"Episode {lane + 1}   {time_index * float(trajectory['dt']):.1f}s"
                if not trajectory["valid"][time_index, lane]:
                    label += "   ended"
                cv2.putText(panel, label, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                panels.append(panel)
            mosaic = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))
            video.write(mosaic)
            if time_index in (0, len(trajectory["qpos"]) // 2, len(trajectory["qpos"]) - 2):
                cv2.imwrite(str(directory / f"frame_{time_index:04d}.png"), mosaic)
    finally:
        video.release()
        renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    render(parser.parse_args().directory)
