import json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
old=here.parent/'第三十轮'
out={}
rng=np.random.default_rng(923547)
for domain in ('normal','off'):
    ds=[]
    for lab in 'AB':
        r=json.loads((old/f'fusion_supportmix30_{lab}_{domain}.json').read_text())
        assert [v['condition'] for v in r['rows']]==['reference','normal','mixed']
        a,b=[np.asarray(r['rows'][i]['passed'],dtype=int) for i in [0,2]]
        ds.append(b-a)
    draw=sum(rng.choice(d,(12000,len(d))).mean(1) for d in ds)/2
    out[domain]=dict(delta_pp=100*float(np.mean(ds)),ci_pp=(100*np.quantile(draw,[.025,.975])).tolist())
(here/'随机支撑相对原策略两批.json').write_text(json.dumps(out,indent=2))
print(out)
