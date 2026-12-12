"""Update the spin report during the existing GMH15 desktop progress check."""
from datetime import datetime
from pathlib import Path
import json
import subprocess
from zoneinfo import ZoneInfo


def update():
    root=Path(__file__).resolve().parent
    command=['/usr/bin/ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','LogLevel=ERROR',
             '3090','cd ~/simtoolreal-gmh15-3090/supermimic_spin && python3 status.py']
    data=json.loads(subprocess.check_output(command,stderr=subprocess.DEVNULL,timeout=25))
    metrics=data['metrics']
    now=datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M')
    rows=['# GMH15 SuperMimic 固定轴旋转','',f'纽约时间 {now}。训练进程{"运行中" if data["train"] else "已停止"}，评测进程{"运行中" if data["assess"] else "已停止"}。',
          '',f'最近记录为第 {metrics.get("iteration",0):,} 次更新，累计 {metrics.get("sim_steps",0):,} 个物理仿真样本。第 8,000 次更新起加入交替换指探索，继续训练至达到对照标准或手动暂停。',
          '', '固定轴 +X，54 mm、120 g。沿用 PPO 直接起转的起点、摩擦与 60 秒判据。此前 PPO 独立复验为 92/100，掉落 0 次，净转中位数 20.98 圈，末 10 秒 3.56 圈。',
          '', '| 更新次数 | 测试种子 | 通过 / 100 | 掉落 | 净转中位圈数 | 末 10 秒中位圈数 |','|---:|---:|---:|---:|---:|---:|']
    for r in data['results']:
        rows.append(f'| {r["iteration"]:,} | {r["seed"]} | {r["passed"]} | {r["drops"]} | {r["median_turns"]:.2f} | {r["median_last10"]:.2f} |')
    if not data['results']:
        rows.extend(['','等待首份完整的 60 秒成绩。'])
    tmp=root/'进展.tmp'
    tmp.write_text('\n'.join(rows)+'\n')
    tmp.replace(root/'进展.md')
    marks=root/'alerts.json'
    seen=json.loads(marks.read_text()) if marks.exists() else []
    confirmed=[r for r in data['results'] if r['seed']!=320711]
    best=max(confirmed,key=lambda r:r['passed'],default=None)
    events=[]
    if best:
        levels=[x for x in (1,50,80,92) if best['passed']>=x]
        # Use stable milestone keys while showing the actual observed result.
        keys=[f'复验门槛 {x}' for x in levels]
        if any(k not in seen for k in keys):
            seen.extend(k for k in keys if k not in seen)
            events.append(f"第 {best['iteration']:,} 次更新独立复验通过 {best['passed']}/100，掉落 {best['drops']} 次")
    if data['verified']:
        events.append('独立复验达到对照标准')
    if not data['train'] and not data['verified']:
        events.append('训练进程已停，请查看最后一次评测')
    new=[e for e in events if e not in seen]
    if new:
        subprocess.run(['/usr/bin/osascript','-e','on run argv\ndisplay notification (item 1 of argv) with title "GMH15 SuperMimic"\nend run','，'.join(new)],check=True)
        marks.write_text(json.dumps(seen+new,ensure_ascii=False))

if __name__=='__main__':
    update()
