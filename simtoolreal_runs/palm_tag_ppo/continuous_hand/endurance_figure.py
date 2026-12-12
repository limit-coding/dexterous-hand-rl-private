"""Plot cumulative eligibility and forward turns, cross-checking each minute from raw traces."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def render(path):
    data=json.loads(path.read_text())
    assert data['seconds']==180 and len(data['minutes'])==3
    raw=path.with_name(path.name.replace('_180s.json','_trace.npz'))
    with np.load(raw) as z:
        delta=z['rotation']
        layout=z['layout']
    assert delta.shape[0]==9000
    np.testing.assert_array_equal(layout,data['layout'])
    times=np.arange(9001)*.02
    plt.rcParams.update({'font.family':'PingFang HK','axes.spines.top':False,'axes.spines.right':False,
                         'font.size':10})
    fig,axes=plt.subplots(1,2,figsize=(9.7,4.2))
    for idx,color in [(1,'#067d72'),(3,'#ad572d')]:
        arm,radius=data['arms'][idx]
        assert arm=='sixth'
        lane=layout[idx]
        turns=np.vstack((np.zeros(len(lane)),np.cumsum(delta[:,lane],axis=0,dtype=float)/(2*np.pi)))
        end=np.asarray(data['first_end'])[lane]
        failed=(end>=0)[None,:] & (np.arange(9001)[:,None]>=end[None,:])
        failed[100:] |= (turns[100:]-turns[:-100])*360 < 15.
        for t,m in zip((3000,6000,9000),data['minutes']):
            failed[t] |= (turns[t]-turns[t-3000]<6.) | (turns[t]-turns[t-500]<1.)
            still=~failed[:t+1].any(0)
            np.testing.assert_array_equal(still,np.asarray(m['cumulative_passed'])[lane])
        eligible=~np.maximum.accumulate(failed,axis=0)
        count=int(eligible[-1].sum())
        curve=turns[:,eligible[-1]]
        legend=f'±{radius:g} mm'
        axes[0].plot(times,eligible.mean(1)*100,color=color,lw=2,label=legend)
        axes[0].annotate(str(count),(179,count),xytext=(-4,6),textcoords='offset points',color=color,ha='right')
        median=np.median(curve,axis=1)
        low,high=np.quantile(curve,[.1,.9],axis=1)
        axes[1].fill_between(times[::10],low[::10],high[::10],color=color,alpha=.12)
        axes[1].plot(times[::10],median[::10],color=color,lw=1.6,ls='-' if idx==1 else '--',label=legend)
    for a in axes:
        for sec in (60,120):
            a.axvline(sec,color='#a0a6aa',ls=':',lw=1,zorder=0)
        a.set_xlim(0,180)
        a.set_xticks(np.arange(0,181,30))
        a.set_xlabel('复位后的时间（秒）')
        a.grid(axis='y',alpha=.2)
    axes[0].set_ylim(0,103);axes[0].set_ylabel('持续达标的起点（%）');axes[0].set_title('每种摆放范围各 100 次')
    axes[0].legend(frameon=False,loc='lower right',title='初始位置误差')
    axes[1].set_title('三分钟成功回合的累计净圈数');axes[1].set_ylabel('沿 +X 净转圈数')
    axes[1].set_ylim(0,35)
    axes[1].legend(frameon=False,loc='upper left')
    fig.tight_layout()
    fig.savefig(path.with_name('三分钟连续拨动.png'),dpi=175)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    render(p.parse_args().path)
