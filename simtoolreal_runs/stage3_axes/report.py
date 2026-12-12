"""Mirror the small evaluation results and refresh the local progress report."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo

root = Path(__file__).resolve().parent
remote = """
import json,re
from pathlib import Path
p=Path.home()/'simtoolreal-gmh15-3090/stage3_axes'
epoch=re.findall(r'epoch +: ([0-9,]+) /',(p/'run/train.log').read_text())
files=[p/'baseline.json']+sorted((p/'checks').glob('*/*.json'))
print(json.dumps(dict(epoch=epoch[-1] if epoch else None,done=(p/'monitor_done').exists(),
    results={str(f.relative_to(p)):json.loads(f.read_text()) for f in files if f.is_file()})))
"""

def refresh():
    data = json.loads(subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','3090','python3 -'],
        input=remote,text=True,capture_output=True,check=True,timeout=25).stdout)
    now = datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M')
    rows = ['# GMH15 第三阶段训练', '', f'纽约时间 {now}，最近训练记录为第 {data["epoch"]} 轮。起点为接触奖励版第 28,600 轮，首批训练上限为 29,200 轮。', '',
        '每回合沿世界 XY 平面中的一根指定轴持续旋转 60 秒，−5°、0°、+5° 分别验收。方块为 54 mm、120 g，沿用原抓姿和摩擦配置。', '',
        '单次须无掉落、沿指定轴净转至少 6 圈、末 10 秒至少 1 圈、任意连续 2 秒向前净转至少 15°。从相邻姿态重建三维实际转轴，全程与指令轴夹角须不超过 2.5°，且 6 个不重叠的 10 秒段至少 4 段误差不超过 4°。每个方向在独立的 100 次里至少通过 80 次才达标。','',
        '旧模型不提供新增的显式方向输入。有 92 次通过阶段二的旧轨迹可供比较，直转指令下，这些回合全程实际水平偏角中位数为 −11.42°。', '',
        '| 模型与测试 | 指令 | 回合数 | 连续转动达标 | 含轴精度通过 | 掉落 | 未掉落有效回合的实际水平偏角中位数 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    labels = {'selection':'选模','independent':'独立复验','interpolation':'未训练中间角'}
    for f,rec in data['results'].items():
        dest = root/f
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(rec,indent=2)+'\n')
        label = '阶段二原模型' if f=='baseline.json' else f'{dest.parent.name} 轮 {labels[dest.stem]}'
        for row in rec['rows']:
            yaw = row['median_yaw_survivors']
            yaw_text = '—' if yaw is None else f'{yaw:.2f}°'
            rows.append(f"| {label} | {row['command_deg']:+g}° | {row['trials']} | {row['spin60']} | {row['passed']} | {row['drops']} | {yaw_text} |")
    if not data['results']:
        rows.extend(['','首批测试正在进行。'])
    tmp=root/'进展.md.tmp'
    tmp.write_text('\n'.join(rows)+'\n')
    tmp.replace(root/'进展.md')
    return data['done']

if __name__=='__main__':
    while True:
        try:
            if refresh():
                break
        except (ValueError, subprocess.SubprocessError) as exc:
            print(exc, flush=True)
        time.sleep(45)
