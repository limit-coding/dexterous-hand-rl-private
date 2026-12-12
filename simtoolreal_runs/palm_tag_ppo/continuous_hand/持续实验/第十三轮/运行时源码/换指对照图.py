import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

folder=Path(__file__).resolve().parents[1]
s=json.loads((folder/'换指节奏两批复验.json').read_text())
plt.rcParams.update({'font.family':'PingFang HK','font.size':11,'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False})
fig,(a,b)=plt.subplots(1,2,figsize=(9.8,4.3),layout='constrained')
colors=['#667881','#108076']
for j,arm in enumerate(['原节奏','新节奏']):
    row=s['rows'][j]
    nums=[row['passed'],row['dropped']]
    x=np.arange(2)+(j-.5)*.34
    bars=a.bar(x,np.array(nums)/s['n']*100,.31,color=colors[j],label=arm)
    a.bar_label(bars,labels=[f'{n}/384' for n in nums],padding=3,fontsize=10)
a.set(xticks=[0,1],xticklabels=['严格通过 60 秒','掉落'],ylim=(0,53),ylabel='占全部起点的比例',
      title='两批独立起点，共 384 个')
a.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
a.legend(frameon=False)
for seed,marker,c in [(375842,'o','#108076'),(814732,'^','#a6542a')]:
    m=json.loads((folder/f'fusion_cyclespeed12_{seed}_shared_motion.json').read_text())['motion']
    x,y=[100*np.array(row['backwards_fraction']) for row in m]
    b.scatter(x,y,s=20,marker=marker,color=c,alpha=.7,label='第一批' if marker=='o' else '第二批')
low,high=b.get_xlim()
low=min(low,b.get_ylim()[0])-.5;high=max(high,b.get_ylim()[1])+.5
b.plot([low,high],[low,high],ls='--',lw=1,color='#829297')
b.set(xlim=(low,high),ylim=(low,high),xlabel='原节奏的回摆时段占比',ylabel='新节奏的回摆时段占比',
      title='两种动作都通过的 73 个起点')
b.xaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
b.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
b.legend(frameon=False)
fig.savefig(folder/'换指节奏与回摆对照.png',dpi=175)
