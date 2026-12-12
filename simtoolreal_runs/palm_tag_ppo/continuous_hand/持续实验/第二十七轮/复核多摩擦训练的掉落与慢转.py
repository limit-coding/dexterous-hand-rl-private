from pathlib import Path
import json
import numpy as np

p=Path(__file__).resolve().parent
src=p.parent/'第二十二轮'
seeds=[862714,354981]
trials={}
for s in seeds:
    stem=f'fusion_padtrain22_{s}'
    report=json.loads((src/(stem+'.json')).read_text())
    late=json.loads((p/(stem+'_late.json')).read_text())
    early=json.loads((p/(stem+'_gates.json')).read_text())
    assert s==late['seed']==report['seed']==early['seed']
    for row,post,pre in zip(report['rows'],late['rows'],early['rows'],strict=True):
        name=row['condition']
        assert name==post['condition']==pre['condition'] and not any(row['invalid'])
        a=np.array(post['first12_qualified'])
        b=np.array(post['qualified_late48'])
        pass60=np.array(row['passed'])
        held=~np.array(row['drops'])
        assert np.all(~pass60|a)
        drop=np.array(pre['first_drop_tick'])<=3000
        np.testing.assert_array_equal(drop,~held)
        g=next(v for v in pre['gates'] if v['time_s']==12.)
        assert g['time_s']==12. and g['remaining']==int(a.sum())
        stats=dict(first12=a,late48=b,strict=pass60,intact_under_gate=held & ~pass60,
            early_good_late_drop=a&~held,
            early_good_later_slow=a&held&(np.array(pre['first_slow_end_tick'])<=3000),
            early_good_missing_turns_only=a&held&~pass60&(np.array(pre['first_slow_end_tick'])>3000),
            missed_early_late_good=~a&b)
        trials.setdefault(name,[]).append(stats)
rows={}
for name,rs in trials.items():
    rows[name]={k:sum(int(r[k].sum()) for r in rs) for k in rs[0]}
    row=rows[name]
    assert row['first12']==row['strict']+row['early_good_late_drop']+row['early_good_later_slow']+row['early_good_missing_turns_only']
rng=np.random.default_rng(739185)
diff={}
for metric in ['first12','late48','strict','intact_under_gate']:
    d=[b[metric].astype(int)-a[metric].astype(int) for a,b in zip(trials['pad50_constant'],trials['pad50_varied'])]
    boot=sum(rng.choice(x,(12000,len(x))).mean(1) for x in d)/len(d)
    diff[metric]=dict(delta_pp=100*float(np.mean(d)),ci_pp=(100*np.quantile(boot,[.025,.975])).tolist())
(p/'多摩擦训练前后段复核.json').write_text(json.dumps(dict(rows=rows,seeds=seeds,paired_50_varied_vs_constant=diff),indent=2))
print({k:v for k,v in rows.items() if k.startswith('pad50')},diff)
