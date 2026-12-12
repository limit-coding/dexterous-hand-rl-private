"""Select the median failure-time pair among trials with opposite 60-s outcomes."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.spatial.transform import Rotation

here = Path(__file__).resolve().parent
rounds = here.parents[1]
report_folder = rounds/'第三十二轮'
trace_folder = rounds/'第三十三轮/近掌慢转信号复核'
pairs = []
for lab in 'AB':
    stem = f'fusion_highmu32_{lab}'
    base = json.loads((report_folder/(stem+'.json')).read_text())
    gates = json.loads((report_folder/(stem+'_gates.json')).read_text())
    ordinary, high = base['rows'][0], base['rows'][3]
    first = np.array(gates['rows'][0]['first_slow_end_tick'])
    drop = np.array(gates['rows'][0]['first_drop_tick'])
    elig = (first > 210) & (first <= 500) & (first < drop) & high['passed'] & (~np.array(ordinary['passed']))
    for j in np.flatnonzero(elig):
        pairs.append((int(first[j]),lab,int(j),base['seed']))
pairs.sort()
tick,lab,j,seed = pairs[len(pairs)//2]
stem = f'fusion_highmu32_{lab}'
with np.load(trace_folder/(stem+'_trace.npz')) as z, np.load(report_folder/(stem+'_initial.npz')) as init:
    lanes = z['layout'][[0,3],j]
    np.testing.assert_array_equal(init['pose'][0,j],init['pose'][3,j])
    pose = z['pose'][:600,lanes]
    q = np.concatenate([init['pose'][[0,3],j,3:][None],pose[:,:,3:]],axis=0)
    start_mm = init['jitter_m'][j]*1000
rot = Rotation.from_quat(q.reshape(-1,4))
delta = np.rad2deg((rot[2:]*rot[:-2].inv()).as_rotvec()[:,0]).reshape(600,2)
cum = np.vstack([np.zeros(2),delta.cumsum(0)])
roll = cum[100:]-cum[:-100]
assert np.flatnonzero(roll[:,0]<15)[0]+100==tick and roll[:,1].min()>=15
colors=['#a24023','#00635b']
font_manager.fontManager.addfont('/Users/limit/Library/Fonts/NotoSansCJKsc-Regular.otf')
plt.rcParams.update({'font.family':'Noto Sans CJK SC','axes.unicode_minus':False,'font.size':11})
fig,axes = plt.subplots(2,1,figsize=(8.7,5.25),sharex=True,layout='constrained')
fig.suptitle('同一起点换指时，方块沿目标轴转了多少？',fontsize=17)
x=np.arange(601)/50
for ax in axes:
    ax.axvspan(4.2,10,color='#ededde',alpha=.52)
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',alpha=.17)
    ax.axvline(tick/50,color='#6c6461',lw=.9,ls=':')
for i, name in enumerate(['标准掌面','高摩擦掌面']):
    axes[0].plot(x,cum[:,i],color=colors[i],label=name,lw=1.8)
    axes[1].plot(x[100:],roll[:,i],color=colors[i],lw=1.8)
axes[0].legend(frameon=False,loc='upper left',ncols=2)
axes[0].set_ylabel('累计净转角（°）')
axes[1].set_ylabel('最近两秒净转角（°）')
axes[1].axhline(15,color='#343033',ls='--',lw=1.)
axes[1].annotate(f'{tick/50:.2f} 秒首次低于 15°',xy=(tick/50,roll[tick-100,0]),xytext=(tick/50+.3,-13),
                 arrowprops=dict(arrowstyle='-',color='#484848'),fontsize=10)
axes[1].scatter(tick/50,roll[tick-100,0],color=colors[0],s=24,zorder=3)
axes[1].set_ylim(bottom=min(-22,roll.min()-5))
axes[1].set(xlabel='仿真时间（秒）', xlim=(0,12), xticks=[0,2,4.2,6,8,10,12])
axes[0].set_title(f'阴影为 4.2 至 10 秒换指时段。两组均保留托举，使用同一套编码器＋五指触觉策略。',fontsize=10,loc='left')
fig.savefig(here/'换指净转角对照.png',dpi=180)
(here/'图示选取.json').write_text(json.dumps(dict(seed=seed,lab=lab,trial=j,eligible_pairs=len(pairs),median_index=len(pairs)//2,
    first_slow_s=tick/50,jitter_mm=start_mm.tolist(),criterion='nominal first loss from slow in (4.2,10], held then; high passes whole minute; median by loss time',
    net_at_loss=roll[tick-100].tolist()),indent=2))
