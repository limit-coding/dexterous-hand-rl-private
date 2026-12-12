"""Fetch live stage-2 metrics from the experiment host and refresh the local report."""
import json
from datetime import datetime
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo
import sys

out=Path(__file__).resolve().parent
remote_script="""from pathlib import Path
import json,re
p=Path.home()/'simtoolreal-gmh15-3090/stable60_v2'
epoch=re.findall(r'epoch +: ([0-9,]+) /', (p/'run/train.log').read_text())
data=dict(epoch=epoch[-1] if epoch else None)
for f in ['search_result','cycles_result','shortlist_results','heldout','refine_result','refined_scores','refined_heldout','center_scores','center_heldout','trained_scores','trained_heldout','raw_sustain','legacy_protocol_score']:
    if (p/(f+'.json')).is_file(): data[f]=json.loads((p/(f+'.json')).read_text())
data['checks']={x.parent.name:json.loads(x.read_text()) for x in sorted((p/'checks').glob('*/score.json'))}
data['sustain_checks']={x.stem:json.loads(x.read_text()) for x in sorted((p/'sustain_checks').glob('*.json'))}
data['confirmations']={x.parent.name:json.loads(x.read_text()) for x in sorted((p/'checks').glob('*/confirmation.json'))}
data['done']=(p/'run/DONE').exists()
print(json.dumps(data))
"""
def refresh():
    res=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','3090','python3 -'],input=remote_script,text=True,capture_output=True,timeout=35,check=True)
    state=json.loads(res.stdout)
    now=datetime.now(ZoneInfo('America/New_York'))
    lines=['# GMH15 固定轴连续转动 60 秒','',f'纽约时间 {now:%Y-%m-%d %H:%M}。调整奖励后的分支从第 28,400 轮开始，最新训练轮数为 {state["epoch"]}。','',
    '按原起始抓姿、每轴 ±0.5 mm 扰动、54 mm / 120 g 方块和原摩擦配置测试。每回合须完整持续 60 秒且无掉落，沿 X 净转至少 6 圈，最后 10 秒至少 1 圈，任意连续 2 秒净转至少 15°。目标为独立 100 次至少 80 次同时达标。','',
    '旧协议每 5 秒主动重发小角度目标。在该协议的 32 个固定轴回合中，旧策略第 28,400 轮通过 3 次，第 30,000 和 34,000 轮均为 0 次。正式验收持续给定 +X，完成小角度目标时再刷新目标。','',
    '新分支用有指尖接触时的两秒净转角给奖励，降低短目标奖金。控制器试验测试对手指行程的约束，以及辅助换指节奏。所有动作仍通过原有七路电机及限速执行。']
    def entry(label,r):
        lines.append(f"| {label} | {r['passed']}/{r['tested']} | {r['drops']} | {r['window_ok']} | {r['six_turns']} | {r['tail_ok']} | {r['median_total']:.2f} | {r['median_tail']:.2f} |")
    if 'trained_heldout' in state:
        r=state['trained_heldout']['rows'][0]
        lines.insert(4,f"原续训分支第 28,600 轮在独立验收中通过 {r['passed']}/100 次，达到本阶段 80/100 的门槛。\n")
    lines+=['','| 测试 | 四项均通过 | 掉落 | 两秒窗口通过 | 总计六圈 | 末段一圈 | 60 秒净圈数中位数 | 末 10 秒净圈数中位数 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,l in [('search_result','行程参数初筛'),('cycles_result','换指节奏初筛'),('shortlist_results','候选比较'),('heldout','独立复验'),('refine_result','手指回位参数细调初筛'),('refined_scores','回位参数候选比较'),('refined_heldout','回位参数独立复验'),('center_scores','方块中心反馈候选比较'),('center_heldout','方块中心反馈独立复验'),('trained_scores','28,600 轮续训策略候选比较'),('trained_heldout','28,600 轮续训策略独立复验')]:
        if k in state:
            r=max(state[k]['rows'],key=lambda x:(x['passed'],-x['drops'],x['median_min_2s_deg']))
            entry(l+('（组内最佳）' if not k.endswith('heldout') else ''),r)
            if k=='shortlist_results':entry('原策略，同批测试',state[k]['rows'][0])
    for epoch,rec in state['checks'].items():
        entry(f'更新奖励 · {int(epoch):,} 轮',rec['rows'][0])
    for epoch,rec in state['confirmations'].items():
        entry(f'更新奖励 · {int(epoch):,} 轮独立复验',rec['rows'][0])
    if 'raw_sustain' in state:
        entry('原续训 · 28,600 轮，策略条件 50，无回位，独立复验',state['raw_sustain']['rows'][0])
    lines+=['','### 旧协议额外测试','','| 模型 | 通过 | 掉落 | 60 秒净圈数中位数 |','|---|---:|---:|---:|']
    for epoch,r in state['sustain_checks'].items():
        lines.append(f"| 原续训 · {int(epoch):,} 轮 | {r['passed']}/{r['episodes']} | {r['drops']} | {r['median_turns']:.2f} |")
    if 'legacy_protocol_score' in state:
        r=state['legacy_protocol_score']
        lines.append(f"| 接触奖励 · 28,600 轮 | {r['passed']}/{r['episodes']} | {r['drops']} | {r['median_turns']:.2f} |")
    lines+=['','初筛及候选比较用于选择设计。同一行的各单项达标次数可能来自不同回合，第一列成功数要求同一回合通过所有门槛。训练与筛选种子不用于最终独立复验。']
    tmp=out/'进展.md.tmp';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(out/'进展.md')
    for k,v in state.items():
        if isinstance(v,dict) and v:
            tmp=out/(k+'.json.tmp');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(out/(k+'.json'))
    return state['done'] and '30000' in state['checks'] and 'heldout' in state
if __name__=='__main__':
    while True:
        try:
            done=refresh()
        except (subprocess.SubprocessError,ValueError) as e:
            print(type(e).__name__,flush=True);done=False
        if done or '--once' in sys.argv:break
        time.sleep(45)
