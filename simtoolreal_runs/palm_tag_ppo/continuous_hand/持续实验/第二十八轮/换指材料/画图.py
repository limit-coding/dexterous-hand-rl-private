from pathlib import Path
import json
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

folder=Path(__file__).resolve().parent
labels=sys.argv[1]
r=json.loads((folder/f'两指材料与避掌_{labels}.json').read_text())
n=len(r['seeds'])*r['n_per_seed']
path='/System/Library/Fonts/STHeiti Light.ttc'
font_manager.fontManager.addfont(path)
plt.rcParams['font.family']=font_manager.FontProperties(fname=path).get_name()
fig,axs=plt.subplots(1,2,figsize=(10,4.6),sharey=True,layout='constrained')
for arm,(ax,title) in enumerate(zip(axs,['拇指 0.35，无名指 0.65','拇指 0.65，无名指 0.35'])):
    for keys,label,color,offset in [
        (['strict_so_far_210','strict_so_far_600','passed'],'持续拨动达标','#94b9c2',-.18),
        (['clear_and_strict_210','clear_and_strict_600','strict_clear'],'同时全程避掌 >1 mm','#216258',.18)]:
        values=[r['rows'][k]['counts'][arm] for k in keys]
        bars=ax.bar(np.arange(3)+offset,values,width=.34,label=label,color=color)
        ax.bar_label(bars,fontsize=12,padding=3)
    ax.set(xticks=np.arange(3),xticklabels=['4.2 秒','12 秒','60 秒'],ylim=(0,n*.96))
    ax.set_title(title)
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.17)
axs[0].set_ylabel(f'回合数（每组 {n} 次）')
axs[0].legend(frameon=False,loc='upper right')
fig.suptitle('相同平均指腹摩擦下，方块持续转动与避掌的回合数')
fig.savefig(folder/f'换指材料与避掌_{labels}.png',dpi=170)
