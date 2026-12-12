"""Plot direction-resolved first-window motion with time-matched successful references."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def render(folder):
    plt.rcParams.update({'font.family':'PingFang HK','axes.spines.top':False,'axes.spines.right':False,
                         'axes.unicode_minus':False,'font.size':11})
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.6),sharey=True)
    for ax,seed,label in zip(axes,(642971,815439),('第一批','第二批')):
        p=json.loads((folder/f'fusion_bus11_{seed}_slow_motion.json').read_text())
        arm=next(row for row in p['rows'] if row['condition']=='optimized_read_write_entry')
        values=next(v['measures'] for v in arm['time_matched_success'] if v['window']=='first')
        for shift,field,color,legend in [(-.19,'failed_median','#B65C39','握住但未达标'),
                                         (.19,'success_reference_median','#237B70','相同时刻的成功回合')]:
            heights=[values[k][field] for k in ('forward_deg','backward_deg')]
            bars=ax.bar(np.arange(2)+shift,heights,.35,color=color,label=legend)
            ax.bar_label(bars,fmt='%.0f°',padding=2,fontsize=10)
        ax.set_xticks([0,1],['正向转角','反向转角'])
        ax.set_title(f"{label}（{arm['intact_with_slow']} 个未达标回合）")
        ax.set_ylim(0,140)
    axes[0].set_ylabel('两秒内累计转角（度）')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.12,1,1))
    fig.savefig(folder/'首次慢转窗口的正反向转角.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    render(p.parse_args().folder)
