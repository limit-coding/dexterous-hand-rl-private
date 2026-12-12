"""Show the full-cohort time to the first drop or completed slow two-second window."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager
import numpy as np

folder = Path(__file__).resolve().parent
for name in ('PingFang SC','Hiragino Sans GB','Noto Sans CJK SC'):
    if name in font_manager.get_font_names():
        plt.rcParams['font.family'] = name
        break
plt.rcParams['axes.unicode_minus'] = False
files = [json.loads((folder/f'fusion_spawnppo18_{seed}_gates.json').read_text()) for seed in (618734,285641)]
fig, (early, late) = plt.subplots(1,2,figsize=(10,4.5),sharey=True,gridspec_kw={'width_ratios':[1.4,1]})
fig.subplots_adjust(left=.09,right=.96,bottom=.225,top=.80,wspace=.12)
fig.suptitle('持续拨动的差距主要出现在前 12 秒',x=.09,y=.97,ha='left',fontsize=17)
fig.text(.09,.855,'每种策略 320 次仿真起手 · 七路编码器与五指触觉 · 54 mm 方块',color='#44515d',fontsize=11)
t = np.arange(3001)
for key, label, color in [('update_0_scan','原始 PPO','#626c78'),('update_12_scan','专项微调 PPO','#007968')]:
    rows = [next(r for r in data['rows'] if r['condition']==key) for data in files]
    stop = np.concatenate([np.minimum(r['first_drop_tick'],r['first_slow_end_tick']) for r in rows])
    y = 100*(t[:,None]<stop).mean(1)
    for ax in (early,late):
        ax.step(t*.02,y,where='post',lw=2.4,color=color,label=label)
    late.annotate('%g%%' % round(y[-1],1),xy=(60,y[-1]),xytext=(-2,6),textcoords='offset points',
                  color=color,ha='right',fontsize=10)
early.set(ylabel='尚未掉落或出现慢窗口的回合（%）',xlim=(0,12),xticks=np.arange(0,13,2),ylim=(0,104))
late.set(xlim=(12,60),xticks=[12,20,30,40,50,60])
for ax in (early,late):
    ax.grid(axis='y',color='#dce1e5',lw=.8)
    ax.spines[['right','top']].set_visible(False)
    ax.set_xlabel('仿真时间（秒）')
early.legend(loc='lower left',frameon=False)
fig.text(.09,.055,'慢窗口指连续两秒的正向净转角低于 15°。曲线统计持握与窗口条件；满一分钟还需累计至少 6 圈、末 10 秒至少 1 圈。',fontsize=9,color='#43515b')
fig.savefig(folder/'前12秒与后续持续转动.png',dpi=175)
