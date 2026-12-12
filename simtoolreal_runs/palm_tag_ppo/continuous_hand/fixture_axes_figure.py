"""Plot paired differences in continuous-spin success across independent placement cohorts."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def render(path):
    data = json.loads(path.read_text())
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    plt.rcParams.update({'font.family':'PingFang HK', 'axes.unicode_minus':False})
    arms = ('tight_x','tight_y','tight_z','tight_all')
    for key, offset, color, name in (('screen', .12, '#53768c', '首批'), ('repeat', -.12, '#03816e', '独立复验')):
        cohort = data[key]
        effects = [cohort['arms'][arm]['passed']['paired'] for arm in arms]
        y = np.arange(4)[::-1] + offset
        vals = np.asarray([eff['difference_pp'] for eff in effects])
        ci = np.asarray([eff['ci_pp'] for eff in effects])
        ax.errorbar(vals, y, xerr=np.stack((vals-ci[:,0],ci[:,1]-vals)), color=color, label=name,
                    marker='o', lw=1.8, ms=6, capsize=3, linestyle='none')
    ax.set_yticks(np.arange(4)[::-1], ['仅 X','仅 Y','仅 Z','三轴均收紧'], fontfamily='PingFang HK')
    ax.set_ylim(-.5,3.55)
    ax.set_xlim(-16,35)
    ax.axvline(0,color='#757c80',ls='--',lw=1)
    ax.grid(axis='x',alpha=.15)
    ax.set_xlabel('相对三轴 ±3 mm 摆放的成功率变化（百分点）',fontfamily='PingFang HK')
    ax.set_title('收紧至 ±0.5 mm 对连续拨动 60 秒的影响',loc='left',fontfamily='PingFang HK',pad=12)
    ax.legend(frameon=False,loc='upper right',prop={'family':'PingFang HK'})
    for k in ('top','right','left'):
        ax.spines[k].set_visible(False)
    fig.text(.13,.005,'每批各 180 个起点；误差线为按配对起点重抽样的 95% 区间。',fontsize=9,fontfamily='PingFang HK')
    fig.tight_layout(rect=(0,.045,1,1))
    fig.savefig(path.with_name('定位精度与连续拨动.png'),dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    render(p.parse_args().data)
