"""Timing of the effect of disabling support throughout the episode, using all randomized starts."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

here=Path(__file__).resolve().parent
old=here.parents[1]/'第二十九轮'
times=[2,4.2,6,8,10,12,20,40,60]
batches=[]
for lab,seed in zip('AB',[193862,538214],strict=True):
    stem=f'fusion_palmoff29_{lab}'
    g=json.loads((old/(stem+'_gates.json')).read_text())
    r=json.loads((old/(stem+'.json')).read_text())
    assert g['seed']==r['seed']==seed
    states=[]
    for gate,row,name in zip(g['rows'],r['rows'],['ordinary','no_palm_support'],strict=True):
        assert row['condition']==gate['condition']==name and not any(row['invalid'])
        drop,slow=[np.asarray(gate[k]) for k in ['first_drop_tick','first_slow_end_tick']]
        ok=np.minimum(drop,slow)
        states.append([ok,drop])
    batches.append(states)
b=np.asarray(batches)
def metric(t,idx):
    ok=b[:,:,idx,:]>round(t*50)
    v=ok if idx==0 else ~ok
    rng=np.random.default_rng(round(t*50)+5194+idx)
    delta=v[:,1].astype(float)-v[:,0]
    boot=sum(rng.choice(x,(12000,len(x))).mean(1) for x in delta)/2
    return dict(counts=v.sum(axis=(0,2)).tolist(),delta_pp=float(delta.mean()*100),ci_pp=(100*np.quantile(boot,[.025,.975])).tolist())
out={str(t):dict(moving=metric(t,0),dropped=metric(t,1)) for t in times}
(here.parent/'取消支撑后失分时段.json').write_text(json.dumps(out,indent=2,allow_nan=False))
font='/Users/limit/Library/Fonts/NotoSansCJKsc-Regular.otf'
if Path(font).exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
for ix,(title,ylabel) in enumerate([('持续转动到该时刻','仍在持续转动的比例 (%)'),('累计掉落','已经掉落的比例 (%)')]):
    ax=axs[ix]
    for arm,label,color in [(0,'正常掌面','#266387'),(1,'取消掌面与相机壳支撑','#bc531e')]:
        t=np.arange(0,3001,2)
        remaining=b[:,arm,ix,:,None]>t
        vals=(remaining if ix==0 else ~remaining).mean(axis=(0,1))*100
        ax.step(t*.02,vals,where='post',lw=2.1,label=label,color=color)
    ax.axvspan(4.2,10,alpha=.08,color='grey')
    ax.set(xlabel='仿真时间 (秒)',ylabel=ylabel,title=title,xlim=(0,60),ylim=((0,103) if ix==0 else (0,35)))
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',color='#dddddd',linewidth=.7)
axs[0].legend(frameon=False,fontsize=10)
fig.suptitle('GMH15 固定轴拨动  ·  同一起始条件，每组 256 次',fontsize=15)
fig.savefig(here.parent/'连续转动与掉落时段.png',dpi=155)
print({k:(v['moving']['counts'],v['dropped']['counts']) for k,v in out.items()})
