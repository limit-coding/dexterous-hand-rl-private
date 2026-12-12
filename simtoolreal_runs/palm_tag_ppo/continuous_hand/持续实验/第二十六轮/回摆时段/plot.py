from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager

folder=Path(__file__).resolve().parent.parent
for name in ('PingFang SC','Hiragino Sans GB','Noto Sans CJK SC'):
    if name in font_manager.get_font_names():
        plt.rcParams['font.family']=name
        break
d=json.loads((folder/'回摆相位独立复验.json').read_text())
fig,(left,right)=plt.subplots(1,2,figsize=(11.4,4.2),gridspec_kw={'width_ratios':[1.15,1]})
fig.subplots_adjust(left=.073,right=.98,top=.77,bottom=.21,wspace=.28)
fig.suptitle('拨动加速后，回摆增加在哪一段？',x=.073,y=.98,ha='left',fontsize=17)
x=np.arange(8)
for row,color,label in zip(d['B']['mean_reverse_deg_per_100ms'],['#28666e','#b96536'],['原节奏','加速 10%']):
    left.plot(x,row,marker='o',color=color,label=label)
left.set_title('独立验证批，45 个两组均持稳的起点',loc='left',fontsize=11)
left.set_ylabel('每 100 ms 平均反向转角（度）')
left.legend(frameon=False)
for shift,key,color in [(-.18,'A','#8797a4'),(.18,'B','#267a65')]:
    right.bar(x+shift,d[key]['extra_per_bin'],width=.34,color=color,label='选择批' if key=='A' else '验证批')
right.set_title('加速组比原节奏多回摆多少',loc='left',fontsize=11)
right.set_ylabel('每 100 ms 的差值（度）')
right.axhline(0,color='#546773',lw=.8)
right.legend(frameon=False)
for a in [left,right]:
    a.axvspan(-.5,.5,color='#dce7dc',alpha=.55,zorder=0)
    a.set(xticks=x,xticklabels=list(range(1,9)),xlabel='指令周期的八个等分时段',xlim=(-.5,7.5))
    a.spines[['top','right']].set_visible(False)
    a.set_axisbelow(True)
    a.grid(axis='y',color='#e1e8e9')
fig.text(.073,.036,'浅绿色为第一批预选的时段。统计限于中等指腹摩擦下，两种节奏均持稳 60 秒的共同起点。',color='#50606a',fontsize=9)
fig.savefig(folder/'两批回摆与指令周期.png',dpi=160)
