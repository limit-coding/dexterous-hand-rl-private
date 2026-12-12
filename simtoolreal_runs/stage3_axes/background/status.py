import datetime
import json
from pathlib import Path
import re
import shutil
from zoneinfo import ZoneInfo

root = Path(__file__).resolve().parent
stage = root.parent
status = root/'training.json'
state = json.loads(status.read_text()) if status.is_file() else {}
log = Path(state['log']) if state else None
epochs = []
if log and log.exists():
    with log.open('rb') as stream:
        stream.seek(max(0,log.stat().st_size-80000))
        epochs = re.findall(rb'\n  epoch +: ([0-9,]+) /',stream.read())
epoch = epochs[-1].decode() if epochs else '等待训练日志'
date = datetime.datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M')
rows = ['# GMH15 第三阶段 · 后台训练', '', f'纽约时间 {date}。最近日志为第 {epoch} 轮，当前批次目标为 {state.get("target","待启动") :,} 轮。' if state else f'纽约时间 {date}。等待首批启动。', '',
        '3090 服务器每 5 分钟检查训练和测评是否仍在运行。每 200 轮保存一次模型，一张卡继续训练，另一张卡分别测 −5°、0°、+5°，每组 100 回合。每回合 60 秒内目标轴保持不变。','',
        '单个方向须同时满足持续转动和转轴精度要求。整段三维轴误差上限 2.5°，6 个 10 秒段至少 4 段在 4° 内。三个方向都达到 80/100 后使用独立种子复验。','',
        '| 模型与测试 | 指令 | 60 秒连续转动 | 含轴精度通过 | 掉落 | 实际水平偏角中位数¹ |','|---|---:|---:|---:|---:|---:|']
files = [stage/'baseline.json'] + sorted((stage/'checks').glob('*/selection.json'))
recent = sorted((root/'checkpoints').glob('*/selection.json'),key=lambda p:int(p.parent.name))[-6:]
files.extend(recent)
verified = root/'verified.json'
if verified.is_file():
    dest=Path(json.loads(verified.read_text())['path'])
    files.extend(p for p in (dest/'independent.json',dest/'interpolation.json') if p.exists())
for p in files:
    label='阶段二起点' if p.name=='baseline.json' else p.parent.name+' 轮'+{'selection':' 选模','independent':' 独立复验','interpolation':' 中间角'}[p.stem]
    for r in json.loads(p.read_text())['rows']:
        yaw=r['median_yaw_survivors']
        angle='—' if yaw is None else f'{yaw:.2f}°'
        rows.append(f'| {label} | {r["command_deg"]:+g}° | {r["spin60"]}/{r["trials"]} | {r["passed"]}/{r["trials"]} | {r["drops"]} | {angle} |')
rows.extend(['','¹ 统计完整且有效的未掉落回合。表中保留原训练结果和最近六批，全部成绩保存在服务器的 checkpoints 目录。'])
tmp=root/'status.md.tmp'
tmp.write_text('\n'.join(rows)+'\n')
tmp.replace(root/'status.md')
