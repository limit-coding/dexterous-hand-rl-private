"""Overlay cumulative turns on a rendered episode (one angle value per frame).

Usage: python label_turns.py DEGREES.npy VIDEO.mp4 OUTPUT.mp4 TITLE FPS
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

degrees_path, video, output, title, fps = sys.argv[1:6]
degrees = np.load(degrees_path)
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 26)
with tempfile.TemporaryDirectory() as tmp:
    frames = Path(tmp)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", video, str(frames / "%04d.png")], check=True)
    files = sorted(frames.glob("*.png"))
    for index, path in enumerate(files):
        value = float(degrees[min(index, len(degrees) - 1)])
        image = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(image, "RGBA")
        draw.rectangle((0, image.height - 78, image.width, image.height), fill=(0, 0, 0, 170))
        draw.text((12, image.height - 74), title, font=font, fill="white")
        draw.text((12, image.height - 40), f"累计转动：{value / 360:4.2f} 圈（{value:5.0f}°）",
                  font=font, fill=(255, 220, 80))
        image.save(path)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", fps, "-i", str(frames / "%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", output], check=True)
print("wrote", output, len(files), "frames")
