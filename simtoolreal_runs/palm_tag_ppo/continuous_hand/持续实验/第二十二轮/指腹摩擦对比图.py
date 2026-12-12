"""Render pooled, paired friction results and show the denominator at every stage."""
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
import numpy as np

folder = Path(__file__).resolve().parent
summary = folder.parent/'第二十轮/指腹四档摩擦两批.json'
gate = folder/'四档摩擦前12秒两批.json'
for font in ('PingFang SC','Hiragino Sans GB','Noto Sans CJK SC'):
    if font in font_manager.get_font_names():
        plt.rcParams['font.family'] = font
        break
plt.rcParams['axes.unicode_minus'] = False


def draw():
    report, gates = (json.loads(p.read_text()) for p in (summary,gate))
    n = report['n']
    assert n == 192 and report['seeds'] == [415827,863519]
    rows = {row['condition']:row for row in report['rows']}
    levels = (8,5,3,1)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.6,4.9))
    fig.subplots_adjust(left=.08,right=.98,top=.75,bottom=.19,wspace=.23)
    fig.suptitle('指腹变滑后，还能连续拨动多久？',x=.08,y=.97,ha='left',fontsize=18)
    fig.text(.08,.855,'54 mm 方块 · 固定轴 · 编码器与五指触觉共同控制 · 两批独立仿真，每种条件 192 个起点',fontsize=10,color='#526068')
    x = np.arange(len(levels))
    for key,label,color,offset in [('parent','原策略','#86969d',-.18),('tuned','起点专项 PPO','#087969',.18)]:
        counts = [rows[f'pad{mu}_{key}']['passed'] for mu in levels]
        bars = ax.bar(x+offset,counts,width=.33,label=label,color=color)
        ax.bar_label(bars,fontsize=9,padding=2)
    ax.set_title('一分钟严格通过的次数',loc='left')
    ax.legend(frameon=False,fontsize=9)
    names = [f'pad{mu}_tuned' for mu in levels]
    series = [('eventual_pass','一分钟通过','#087969'),('later_slow_without_drop','后来出现慢窗口','#d49947'),
              ('only_turn_or_tail','总圈数或末段不足','#ad85a4'),('later_drop','后来掉落','#7c8891')]
    bottom = np.zeros(len(names))
    for metric,label,color in series:
        counts = [gates[name][metric] for name in names]
        if any(counts):
            bx.bar(x,counts,bottom=bottom,width=.52,label=label,color=color)
        bottom += counts
    for i,name in enumerate(names):
        assert bottom[i] == gates[name]['remaining'] and rows[name]['passed'] == gates[name]['eventual_pass']
        bx.text(i,bottom[i]+3,str(int(bottom[i])),ha='center',fontsize=9)
    bx.set_title('专项 PPO 前 12 秒达标后，最终结果',loc='left')
    bx.legend(frameon=False,fontsize=8,loc='upper right')
    for axis in (ax,bx):
        axis.spines[['top','right']].set_visible(False)
        axis.set_xticks(x,[f'{mu/10:.1f}' for mu in levels])
        axis.set_xlabel('指腹摩擦参数（仿真）')
        axis.set_ylim(0,192)
        axis.set_axisbelow(True)
        axis.grid(axis='y',color='#e3e8e9')
    fig.text(.08,.045,'一分钟通过要求全程持稳，每个两秒窗口至少 15°，总计至少 6 圈，末 10 秒至少 1 圈。',fontsize=9,color='#48545a')
    fig.savefig(folder/'指腹摩擦与一分钟拨动.png',dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    while not (summary.exists() and gate.exists()):
        time.sleep(30)
    draw()
