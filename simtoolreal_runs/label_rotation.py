"""Overlay the cube's rotation away from its start orientation on a rendered episode.

Usage: python label_rotation.py ANGLES.npy ENV VIDEO.mp4 OUTPUT.mp4 TITLE
ANGLES.npy holds (steps, episodes) degrees from the start orientation. Output is half speed.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

angles_path, env, video, output, title = sys.argv[1:6]
angle = np.load(angles_path)[:, int(env)]
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 26)
with tempfile.TemporaryDirectory() as tmp:
    frames = Path(tmp) / "frames"
    frames.mkdir()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", video, str(frames / "%04d.png")], check=True)
    files = sorted(frames.glob("*.png"))
    peak = 0.0
    for index, path in enumerate(files):
        value = float(angle[min(index, len(angle) - 1)])
        peak = max(peak, value)
        image = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(image, "RGBA")
        draw.rectangle((0, image.height - 78, image.width, image.height), fill=(0, 0, 0, 170))
        draw.text((12, image.height - 74), title, font=font, fill="white")
        draw.text((12, image.height - 40), f"离开始朝向：{value:5.0f}°    最大：{peak:5.0f}°",
                  font=font, fill=(255, 220, 80))
        image.save(path)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "25", "-i", str(frames / "%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", output], check=True)
print("wrote", output, len(files), "frames")
