from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

folder = Path(__file__).resolve().parent
font_manager.fontManager.addfont("/System/Library/Fonts/STHeiti Light.ttc")
plt.rcParams["font.family"] = font_manager.FontProperties(fname="/System/Library/Fonts/STHeiti Light.ttc").get_name()
end = json.loads((folder.parent / "第二十二轮/多摩擦训练两批.json").read_text())
early = json.loads((folder / "多摩擦训练前后段复核.json").read_text())["rows"]
rows = {r["condition"]: r for r in end["rows"]}
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
baseline = ["warm", "constant", "varied"]
for ax, pad, title, metric, label in zip(
    axes, ["30", "50"], ["较滑指腹（摩擦 0.3）", "中等摩擦指腹（摩擦 0.5）"],
    ["held_to_end", "first12"], ["持住 60 秒", "前 12 秒连续达标"]
):
    keys = ["pad" + pad + "_" + suffix for suffix in baseline]
    prior = [(early[k] if metric == "first12" else rows[k])[metric] for k in keys]
    for offset, values, color, name in [(-.19, prior, "#8abeb9", label),
                 (.19, [rows[k]["passed"] for k in keys], "#134c69", "整分钟连续达标")]:
        bars = ax.bar(np.arange(3) + offset, values, .35, color=color, label=name)
        ax.bar_label(bars, padding=3, fontsize=12)
    ax.set_xticks(range(3), ["原策略", "固定材料续训", "多材料续训"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("次数（每组共 192 次）")
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(folder / "不同摩擦下的持稳与连续转动.png", dpi=180)
