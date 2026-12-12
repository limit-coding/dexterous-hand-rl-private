from pathlib import Path
import json
import numpy as np
folder=Path(__file__).resolve().parent
source=folder.parent/'第二十二轮'
windows=[(0,100),(100,210),(210,400),(400,600),(600,3000)]
out={}
for seed in (862714,354981):
    prefix=f'fusion_padtrain22_{seed}'
    g=json.loads((folder/(prefix+'_gates.json')).read_text())
    report=json.loads((source/(prefix+'.json')).read_text())
    for gate,row in zip(g['rows'],report['rows'],strict=True):
        assert row['condition']==gate['condition'] and not any(row['invalid'])
        drop=np.array(gate['first_drop_tick'])
        slow=np.array(gate['first_slow_end_tick'])
        passed=np.array(row['passed'])
        first=np.minimum(drop,slow)
        net_or_tail=(first>3000)&~passed
        assert np.all(~passed|(first>3000))
        assert len(first)==np.sum(first<=3000)+np.sum(passed)+np.sum(net_or_tail)
        counts=[]
        for lo,hi in windows:
            lost=(first>lo)&(first<=hi)
            counts.append(dict(first_slow=int((lost&(slow<drop)).sum()),first_drop=int((lost&(drop<=slow)).sum())))
        dest=out.setdefault(row['condition'],[])
        dest.append(dict(seed=seed,n=len(first),bins=counts,passed=int(passed.sum()),only_turn_or_tail=int(net_or_tail.sum())))
pooled={}
for name,rs in out.items():
    pooled[name]=dict(passed=sum(r['passed'] for r in rs),only_turn_or_tail=sum(r['only_turn_or_tail'] for r in rs),
        bins=[{k:sum(r['bins'][i][k] for r in rs) for k in ['first_slow','first_drop']} for i in range(len(windows))])
p=folder/'多摩擦首次失利时段.json'
p.write_text(json.dumps(dict(windows_ticks=windows,pooled=pooled,by_seed=out),indent=2))
print({k:v for k,v in pooled.items() if k.startswith('pad50')})
