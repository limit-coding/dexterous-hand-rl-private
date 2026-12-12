"""Plot command slew in a representative complete episode and cohort-wide threshold crossings."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from count_rate_audit import counts


def render(path,folder):
    cal=json.loads((folder/'motor_counts11.json').read_text())
    with np.load(path) as z:
        success=np.flatnonzero(z['passed'])
        turns=z['delta'][:,success].sum(0,dtype=float)/(2*np.pi)
        lane=int(success[np.argmin(np.abs(turns-np.median(turns)))])
        hand=z['hand'][:,lane]
        seed=int(z['seed'])
    trace=counts((hand[:,7:14].astype(float)+1)/2,cal)
    velocity=np.diff(trace,axis=0)/.1
    sec=np.arange(len(velocity))*.1
    sel=(sec>=10)&(sec<13)
    plt.rcParams.update({'font.family':'PingFang HK','axes.unicode_minus':False,'axes.spines.top':False,
                         'axes.spines.right':False,'font.size':10})
    fig,axes=plt.subplots(2,1,figsize=(8.2,4.7),sharex=True,sharey=True)
    for ax,j,label,color in zip(axes,(2,5),('无名指','拇指掌指关节'),('#166b76','#ae562c')):
        ax.axhspan(-8,8,color='#e8f1ed',alpha=.85)
        ax.hlines([-8,8],10,13,linestyles='--',colors='#527d67',lw=1)
        ax.stairs(velocity[sel,j]/1000,np.linspace(10,13,sel.sum()+1),color=color,lw=1.9)
        ax.set_ylim(-14,14);ax.set_yticks([-12,-8,0,8,12])
        ax.set_ylabel(label+'\n千计数/秒')
        ax.set_xlim(10,13)
    axes[0].set_title('成功回合中的电机目标速度',loc='left')
    axes[1].set_xlabel('仿真时间（秒）')
    fig.text(.12,.01,'每段为 100 毫秒的平均目标速度。绿色范围为现有驱动每路 ±8000 计数/秒的设定。',fontsize=9)
    fig.tight_layout(rect=(0,.045,1,1))
    fig.savefig(folder/'成功回合的电机目标速度.png',dpi=175)
    plt.close(fig)
    (folder/'目标速度示例.json').write_text(json.dumps(dict(seed=seed,trial=lane,seconds=sec[sel].tolist(),
                  net_turns=float(turns[np.where(success==lane)[0][0]]),counts_per_second=velocity[sel].tolist()),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('folder',type=Path)
    a=p.parse_args()
    render(a.archive,a.folder)
