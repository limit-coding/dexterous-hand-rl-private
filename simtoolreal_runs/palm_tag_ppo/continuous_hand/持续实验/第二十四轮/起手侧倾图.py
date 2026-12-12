from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from scipy.spatial.transform import Rotation

folder=Path(__file__).resolve().parent
for name in ('PingFang SC','Hiragino Sans GB','Noto Sans CJK SC'):
    if name in font_manager.get_font_names():
        plt.rcParams['font.family']=name
        break
angles=[]
for label in 'AB':
    with np.load(folder.parent/'第二十轮'/f'fusion_fixturelong20_{label}_successful_poses.npz') as z:
        q=z['pose'][:600,z['arms']=='fixture_scan',3:]
    v=Rotation.from_quat(q.reshape(-1,4)).apply([1.,0.,0.]).reshape(600,-1,3)
    angles.append(np.rad2deg(np.arctan2(np.linalg.norm(v[:,:,1:],axis=2),v[:,:,0])))
a=np.concatenate(angles,axis=1)
low,mid,high=np.quantile(a,[.1,.5,.9],axis=1)
t=np.arange(1,601)/50
fig,(left,right)=plt.subplots(1,2,figsize=(11,4.25),gridspec_kw={'width_ratios':[1.45,1]})
fig.subplots_adjust(left=.065,right=.97,top=.77,bottom=.18,wspace=.3)
fig.suptitle('起手时方块侧倾，随后有多容易接近手掌？',x=.065,ha='left',fontsize=17)
left.set_title('三分钟达标的 123 次拨动',loc='left',fontsize=12)
left.fill_between(t,low,high,color='#acd8d0',label='各时刻第 10 至 90 百分位')
left.plot(t,mid,color='#166f62',lw=1.8,label='各时刻中位数')
left.axhline(30,color='#aa6433',ls='--',lw=1.2)
left.axvline(4.2,color='#59656c',ls=':',lw=1)
left.text(4.32,31.2,'4.2 秒',fontsize=9,color='#59656c')
left.set(xlim=(0,12),ylim=(0,max(37,high.max()+2)),xlabel='从初始夹持算起（秒）',ylabel='标记面相对目标轴的侧倾（度）')
left.legend(loc='lower right',frameon=True,fontsize=8)
right.set_title('第 4.2 秒仍持稳、此前全程避掌的 203 次',loc='left',fontsize=11)
records=json.loads((folder/'起手侧倾与后续结果.json').read_text())['by_seed']
for j,(flag,color,label) in enumerate([(False,'#527d90','侧倾始终 ≤30°'),(True,'#bb7542','侧倾曾 >30°')]):
    rows=[r for r in records if r['seconds']==4.2 and r['arm']=='fixture_scan' and r['over30']==flag]
    vals=[100*r['new_near_by_10s']/r['still_clear'] for r in rows]
    bars=right.bar(np.arange(2)+(j-.5)*.32,vals,width=.3,color=color,label=label)
    right.bar_label(bars,labels=[f"{r['new_near_by_10s']}/{r['still_clear']}" for r in rows],padding=3,fontsize=10)
right.set(xticks=[0,1],xticklabels=['第一批','第二批'],ylim=(0,117),ylabel='至第 10 秒首次接近到 1 mm 内（%）')
right.legend(frameon=True,framealpha=.97,fontsize=8,loc='lower right')
for ax in [left,right]:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',color='#e5e9ea')
    ax.set_axisbelow(True)
fig.savefig(folder/'起手侧倾与近掌.png',dpi=160)
