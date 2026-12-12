"""Describe matched original and limited two-second rotation windows for retained pairs."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def extract(path):
    report = json.loads(path.read_text())
    with np.load(path.with_name(path.stem + '_trace.npz')) as archive:
        pose, layout = archive['pose'], archive['layout']
    entry = report.get('mode') == 'validate' and 'rows' in report and 'entry' in report['rows'][0]
    a, b = report['rows'][:2] if entry else report['ranking'][:2]
    shared = ~np.array(a['drops']) & ~np.array(b['drops']) & ~np.array(a['invalid']) & ~np.array(b['invalid'])
    count = int(shared.sum())
    times = np.arange(100, 601, 5)
    out = dict(entry_trial=entry, seed=report['seed'], total=report['n'], shared=count, times=(times*.02).tolist(), rows=[])
    for row, lanes in zip((a,b), layout[:2]):
        quat = pose[:600, lanes[shared], 3:]
        current = Rotation.from_quat(quat.reshape(-1, 4))
        prev = Rotation.concatenate([Rotation.identity(count), current[:-count]])
        dx = (current * prev.inv()).as_rotvec().reshape(600, count, 3)[:, :, 0]
        cum = np.vstack((np.zeros(count), np.cumsum(dx, axis=0)))
        window = np.rad2deg(cum[times] - cum[times-100])
        out['rows'].append(dict(cps=row.get('cps'), entry=row.get('entry'), percent_at_threshold=100*(window >= 15).mean(1)))
    for row in out['rows']:
        row['percent_at_threshold'] = row['percent_at_threshold'].tolist()
    path.with_name(path.stem+'_profile.json').write_text(json.dumps(out, indent=2))


def plot(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = json.loads(path.read_text())
    plt.rcParams.update({'font.family':'PingFang HK', 'axes.spines.right':False, 'axes.spines.top':False,
                         'axes.unicode_minus':False, 'font.size':11})
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    labels = ['原起手','第一拨相位前移 0.12 周期'] if data.get('entry_trial') else ['原仿真目标', '每秒最多 8000 计数']
    for row, color, label in zip(data['rows'], ['#27786d','#ba552d'], labels):
        ax.plot(data['times'], row['percent_at_threshold'], color=color, lw=2.5, label=label)
    ax.set(ylim=(-3,103), xlim=(2,12), xlabel='两秒窗口结束时刻（秒）', ylabel='该窗口净转至少 15° 的比例（%）')
    ax.grid(axis='y', alpha=.2)
    ax.legend(loc='lower right', frameon=False)
    ax.set_title('相同电机限速下，改变第一拨的起始相位' if data.get('entry_trial') else '电机限速对第一拨的影响', loc='left')
    fig.text(.12,.025,f"取两组均握住至 60 秒的 {data['shared']} 对起点。曲线展示各窗口当下表现。", fontsize=9)
    fig.tight_layout(rect=(0,.07,1,1))
    dest = path.stem+'_两秒窗口.png' if data.get('entry_trial') else '起手两秒窗口对比.png'
    fig.savefig(path.parent/dest, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['extract','plot'])
    p.add_argument('path', type=Path)
    args=p.parse_args()
    (extract if args.mode == 'extract' else plot)(args.path)
