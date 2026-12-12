"""Plot measured axial cube speed by the commanded gait phase."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out=Path(__file__).resolve().parents[1]
data=out.parent/'第十一轮'
plt.rcParams.update({'font.family':'PingFang HK','axes.unicode_minus':False,
                     'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(8.4,3.7),layout='constrained')
for mode,label,color,shift,marker in [('tight','±0.5 mm，17 个通过回合','#087366',-.09,'o'),
                                      ('wide','±3 mm，12 个通过回合','#af522d',.09,'D')]:
    r=json.loads((data/f'fusion_busend11_{mode}_180s_phase.json').read_text())
    x=np.arange(1,13)+shift
    y=np.array([v['net_deg_s'] for v in r['rows']])
    ax.vlines(x,0,y,colors=color,lw=2,alpha=.55)
    ax.scatter(x,y,color=color,s=37,marker=marker,label=label)
ax.axhline(0,color='#37454c',lw=.9)
ax.set(xticks=np.arange(1,13),xlabel='每次拨动周期等分为 12 段',ylabel='方块绕目标轴的平均角速度（度/秒）',
       title='两种摆放精度下，回摆出现在相同的动作阶段')
ax.legend(frameon=False,loc='upper left')
fig.savefig(out/'三分钟回摆的动作阶段.png',dpi=165)
