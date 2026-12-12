from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import json
import subprocess
from zoneinfo import ZoneInfo

root=Path(__file__).resolve().parent
hosts={'3090':'simtoolreal-gmh15-3090/gmh15_sequence','a800':'/fs/fast/u2024000985/Tao/dextrous/gmh15_sequence'}
names={'forward90':'同向 90°','reversals90':'正反交替 90°','spatial':'空间多轴 60°–120°'}
def fetch(host):
    target=hosts[host]
    try:
        data=subprocess.check_output(['/usr/bin/ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','LogLevel=ERROR',host,
                                     'cd '+target+' && python3 snapshot.py'],stderr=subprocess.DEVNULL,timeout=30)
        return host,json.loads(data)
    except (ValueError,subprocess.SubprocessError):
        return host,None

now=datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M')
rows=['# GMH15 连续姿态重定向','',f'纽约时间 {now}。训练每 200 轮留档，评测逐组记录 60 秒内完成目标数、存活与切换表现。','',
      '每次到目标的三维姿态误差连续 3 个控制步小于 10°，立即给出下一目标。切换进展时间统计从新指令发出到误差首次缩小 5° 的时间；未观察到这一步的切换单列。','']
sent=root/'已报告记录.json'
seen=json.loads(sent.read_text()) if sent.exists() else {}
announcements=[]
with ThreadPoolExecutor(2) as pool:
    for host,data in pool.map(fetch,hosts):
        rows+=['## '+host.upper(),'']
        if data is None:
            rows+=['本次未连接到服务器。','']
            continue
        if data.get('paused'):
            rows+=['训练和评测已暂停，已有模型和成绩已保留。','']
        rows.append(f'最近日志为第 {data["epoch"] or "启动中"} 轮，本批目标 {data["target"]:,} 轮。日志更新距本次检查 {data["log_age_s"]} 秒。')
        rows+=['','| 检查点 | 指令 | 目标数均值 | 命中误差中位数 | 完成至少 3 个且存活 | 掉落 | 切换进展中位秒数 | 未见进展/总切换 |','|---|---|---:|---:|---:|---:|---:|---:|']
        checks=list(data['files'].items())
        for k,score in checks:
            dest=root/'成绩'/host/(k+'.json')
            if not dest.is_file():
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_text(json.dumps(score,ensure_ascii=False,indent=2)+'\n')
            for g in score['groups']:
                key=host+'/'+g['task']
                if k.endswith('selection') and g['task']=='spatial':
                    baseline=data['files'].get('initial/baseline',{}).get('groups',[])
                    prior=next((r['three_and_survive'] for r in baseline if r['task']=='spatial'),100)
                    for delta in (20,50):
                        marker=key+'/gain'+str(delta)
                        if marker not in seen and g['three_and_survive']>=prior+delta:
                            announcements.append(f'{host.upper()} 空间目标初筛比起点提高至少 {delta} 个百分点，等待独立复验')
                            seen[marker]=k
                if k.endswith('independent') and g['three_and_survive']>=80 and key not in seen:
                    announcements.append(f'{host.upper()} {names[g["task"]]}独立复验 {g["three_and_survive"]}/100')
                    seen[key]=k
        for k,score in ([p for p in checks if p[0].endswith('baseline')]+[p for p in checks if not p[0].endswith('baseline')][-8:]):
            lbl='起点' if k.startswith('initial') else k.replace('/selection',' 筛选').replace('/independent',' 复验')
            for g in score['groups']:
                n=g['trials']
                lag=g['median_switch_progress_s'];err=g['median_hit_error_deg']
                rows.append(f'| {lbl} | {names[g["task"]]} | {g["mean_goals"]:.2f} | {("—" if err is None else f"{err:.2f}°")} | {g["three_and_survive"]}/{n} | {g["drops"]}/{n} | {("—" if lag is None else f"{lag:.2f}")} | {g["switch_censored"]}/{g["switch_with_progress"]+g["switch_censored"]} |')
        rows.append('')
        if 'reversal_comparisons' in data:
            rows+=['### 30° 换向对照','','两条分支从同一份第 41,600 轮模型续训。每个测试用相同的 100 个起点，达到姿态容差后立即反向。按实际沿 X 的有符号净转角核对方向。','',
                   '| 轮数 | 训练角度 | 测试角度 | 第一次到位 | 反向净转且第二次到位 | 前三次方向均正确且存活 60 秒 | 掉落 |',
                   '|---|---:|---:|---:|---:|---:|---:|']
            for group in data['reversal_comparisons']:
                for r in group:
                    rows.append(f"| {r['epoch']:,} | {r['trained_deg']}° | {r['test_deg']}° | {r['first']}/100 | {r['reverse_second']}/100 | {r['all_three_signed_live']}/100 | {r['drop']}/100 |")
                marker = f"reversal-compare/{group[0]['epoch']}"
                if marker not in seen:
                    scores={r['trained_deg']: r['all_three_signed_live'] for r in group if r['test_deg']==30}
                    announcements.append(f"30° 换向测试，第 {group[0]['epoch']:,} 轮：小角度训练 {scores[30]}/100，原训练 {scores[90]}/100")
                    seen[marker]=True
            rows.append('')
        if data.get('symmetric30'):
            rows += ['### 正反 30° 循环', '',
                     '从初始零位依次转到 +30°、0°、−30°、0°、+30°，到位即切换。每组 100 次，每次观察 60 秒。', '',
                     '| 轮数 | 起点种子 | 到 −30° | 完成一遍且存活 | 完成两遍且存活 | 两遍且最后 10 秒仍到位、存活 | 掉落 |',
                     '|---:|---:|---:|---:|---:|---:|---:|']
            groups = {}
            for r in data['symmetric30']:
                groups.setdefault(r['epoch'], []).append(r)
                rows.append(f"| {r['epoch']:,} | {r['seed']} | {r['reach'][2]} | {r['one_and_live']} | {r['two_and_live']} | {r['late_two_live']} | {r['drops']} |")
            for epoch, scores in groups.items():
                if len(scores) < 2 or epoch == 42200:
                    continue
                for threshold in (1, 20, 50, 80):
                    key = f'symmetric30/late/{threshold}'
                    if key not in seen and min(r['late_two_live'] for r in scores) >= threshold:
                        announcements.append(f"正反 30° 循环第 {epoch:,} 轮，两组各有至少 {threshold}/100 完成两遍、存活且末段仍到位")
                        seen[key] = epoch
            rows.append('')
tmp=root/'进展.md.tmp'
tmp.write_text('\n'.join(rows)+'\n')
tmp.replace(root/'进展.md')
if announcements:
    message='；'.join(announcements)
    subprocess.run(['/usr/bin/osascript','-e','on run argv\ndisplay notification (item 1 of argv) with title "GMH15 连续姿态训练"\nend run',message],check=True)
    sent.write_text(json.dumps(seen,ensure_ascii=False,indent=2))

spin_report = root.parent / 'supermimic_spin' / 'report.py'
if spin_report.is_file():
    import sys
    subprocess.run([sys.executable, str(spin_report)], timeout=35)
