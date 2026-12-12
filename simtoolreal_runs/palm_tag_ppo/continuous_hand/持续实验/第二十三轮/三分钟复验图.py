"""Show independent full-horizon outcomes and why first-minute passes can be lost."""
from pathlib import Path
import json
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager

folder=Path(__file__).resolve().parent
base=folder.parent/'第二十轮'
names=['parent_scan','fixture_scan']
files=[base/f'fusion_fixturelong20_{label}_180s.json' for label in 'AB']
out=folder/'三分钟逐段失利.json'
for name in ('PingFang SC','Hiragino Sans GB','Noto Sans CJK SC'):
    if name in font_manager.get_font_names():
        plt.rcParams['font.family']=name
        break
plt.rcParams['axes.unicode_minus']=False


def analysis():
    endpoint=json.loads((base/'专项PPO三分钟两批.json').read_text())
    clearance=json.loads((base/'专项PPO三分钟避掌.json').read_text())
    records=[json.loads(p.read_text()) for p in files]
    assert [r['seed'] for r in records]==endpoint['seeds']==[614839,375461]
    stats={}
    for i,name in enumerate(names):
        minutes=[]
        for minute in range(3):
            causes={'drop':0,'other_termination':0,'slow':0,'turns':0,'tail':0,'multiple_motion':0}
            values=[]
            accumulated=entering=0
            for record in records:
                assert record['arms'][i][0]==name
                ids=np.asarray(record['layout'][i])
                m=record['minutes'][minute]
                begin=np.ones(len(ids),bool) if not minute else np.asarray(record['minutes'][minute-1]['cumulative_passed'])[ids]
                passed=np.asarray(m['cumulative_passed'])[ids]
                assert np.all(~passed|begin)
                entering+=int(begin.sum())
                accumulated+=int(passed.sum())
                drop_tick=np.asarray(record['first_drop'])[ids]
                end_tick=np.asarray(record['first_end'])[ids]
                ended=(end_tick>=0)&(end_tick<=(minute+1)*3000)
                dropped=(drop_tick>=0)&(drop_tick<=(minute+1)*3000)
                for lane in np.flatnonzero(begin&~passed):
                    j=ids[lane]
                    if dropped[lane]:
                        causes['drop']+=1
                    elif ended[lane]:
                        causes['other_termination']+=1
                    else:
                        flags=[k for k,v,threshold in [('slow','min2',15),('turns','segment_turns',6),('tail','last10',1)] if m[v][j]<threshold]
                        assert flags
                        causes[flags[0] if len(flags)==1 else 'multiple_motion']+=1
                        if minute:
                            values.append(dict(seed=record['seed'],trial=int(lane),flags=flags,min2=float(m['min2'][j]),
                                               segment_turns=float(m['segment_turns'][j]),tail=float(m['last10'][j])))
            assert entering-accumulated==sum(causes.values())
            assert accumulated==endpoint['rows'][minute]['passed']['counts'][i]
            minutes.append(dict(entering=entering,passed=accumulated,causes=causes,new_late_motion_failures=values))
        stats[name]=dict(minutes=minutes,clear_at_end=clearance['counts'][name]['clear_1mm'])
    out.write_text(json.dumps(dict(seeds=endpoint['seeds'],n=endpoint['n'],arms=stats),indent=2,allow_nan=False))
    return stats,endpoint['n']


def draw(stats,n):
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.6,4.5),gridspec_kw={'width_ratios':[1.5,1]})
    fig.subplots_adjust(left=.075,right=.98,bottom=.19,top=.78,wspace=.26)
    fig.suptitle('同一批起点，能连续拨动几分钟？',x=.075,y=.97,ha='left',fontsize=17)
    fig.text(.075,.86,f'54 mm 方块 · 两批独立仿真 · 每种策略均从 {n} 个起点开始 · 七路编码器和五指触觉控制',fontsize=10,color='#47515c')
    x=np.arange(3)
    for name,label,c,shift in [('parent_scan','原始 PPO','#7c8993',-.19),('fixture_scan','起点专项 PPO','#087565',.19)]:
        rows=stats[name]['minutes']
        bars=ax.bar(x+shift,[r['passed'] for r in rows],width=.35,color=c,label=label)
        ax.bar_label(bars,padding=2,fontsize=10)
    ax.set_xticks(x,['到 60 秒','到 120 秒','到 180 秒'])
    ax.set_ylim(0,n)
    ax.set_ylabel('从起点连续达标的次数')
    ax.legend(frameon=False)
    x=np.arange(2)
    baseline=np.zeros(2)
    for key,label,c in [('slow','两秒转角不足','#398873'),('tail','末十秒不足一圈','#d89b58'),('turns','当分钟不足六圈','#9687b4'),
                        ('multiple_motion','多项转动条件失分','#bc7585'),('drop','掉落','#798799'),('other_termination','其他终止','#484d52')]:
        values=[r['causes'][key] for r in stats['fixture_scan']['minutes'][1:]]
        if any(values):
            bars=bx.bar(x,values,bottom=baseline,width=.40,color=c,label=label)
            for bar,val in zip(bars,values):
                if val:
                    bx.text(bar.get_x()+bar.get_width()/2,bar.get_y()+val/2,str(val),ha='center',va='center',color='white')
        baseline+=values
    bx.set_xticks(x,['第二分钟','第三分钟'])
    bx.set_title('专项策略中新增的失利',loc='left',fontsize=12)
    bx.set_ylim(0,max(4,baseline.max()*1.50))
    bx.legend(frameon=False,fontsize=8,ncol=2)
    for a in (ax,bx):
        a.grid(axis='y',color='#e3e8ec')
        a.set_axisbelow(True)
        a.spines[['top','right']].set_visible(False)
    fig.text(.075,.052,'每分钟至少六圈、末十秒至少一圈；全程不掉落，任意连续两秒净转至少 15°，包括跨分钟窗口。',fontsize=9,color='#43515b')
    fig.savefig(folder/'两批三分钟持续拨动.png',dpi=165)
    plt.close(fig)

while not all((base/key).exists() for key in ('专项PPO三分钟两批.json','专项PPO三分钟避掌.json')):
    time.sleep(30)
draw(*analysis())
