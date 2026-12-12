from pathlib import Path
import json
from scipy.stats import binomtest

folder = Path(__file__).resolve().parent
experiments = ('fresh', 'latency', 'material')
lines = ['# 冻结参数独立复验结果', '',
         '| 条件 | 起点种子 | 触觉额外延迟 | 通过 / 总数 | 掉落 | 救回 / 损失 | 中位圈数 |',
         '|---|---:|---:|---:|---:|---:|---:|']
for exp in experiments:
    record = json.loads((folder / f'fusion_{exp}_wave1.json').read_text())
    for row in record['rows']:
        name = {'fresh':'标称复验', 'latency':'触觉延迟', 'material':'方块摩擦 0.5'}[exp]
        label = name + (' · 融合' if row['setting'] else ' · 编码器')
        delay = str(row.get('additional_force_delay_ms',0))+' ms' if row['setting'] else '—'
        changed = f"{len(row['rescued'])} / {len(row['lost'])}" if row['setting'] else '—'
        lines.append(f"| {label} | {row['seed']} | {delay} | {row['passes']}/{record['n_per_seed']} | {row['drops']} | {changed} | {row['net_turns']:.2f} |")
    if exp == 'fresh':
        fusion = [r for r in record['rows'] if r['setting']]
        rescued = sum(len(r['rescued']) for r in fusion)
        lost = sum(len(r['lost']) for r in fusion)
        paired_p = binomtest(rescued, rescued+lost).pvalue if rescued+lost else 1.
lines += ['',f'标称条件 200 个新起点中，融合版相对于同期编码器对照救回 {rescued} 次，损失 {lost} 次。双侧精确配对检验 p = {paired_p:.3f}。延迟和摩擦复用了第一个种子的起点，不并入这 200 次统计。']
(folder / '结果.md').write_text('\n'.join(lines)+'\n')
