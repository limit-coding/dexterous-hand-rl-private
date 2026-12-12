from pathlib import Path
import numpy as np
import json
p=Path(__file__).parent
rng=np.random.default_rng(11736)
base=json.loads((p/'baseline.json').read_text())[0]
out=[dict(base,id=0,pull=[0,1.2,1.2,.6,0,1.2,0])]
for i in range(87):
    strength=rng.uniform(.65,1.9)
    nominal=np.array([.02,.24,.55,.78,.98,.52,.99])
    nominal+=rng.normal(size=7)*[0,.09,.045,.022,0,.05,0]
    d=dict(base,id=float(rng.choice([0,0,0,10,20])),gain=float(rng.uniform(.82,1.18)),anchor=nominal.tolist())
    d['pull']=(strength*np.array([0,rng.uniform(.6,1.5),rng.uniform(.6,1.6),rng.uniform(.2,1.25),0,rng.uniform(.65,1.65),0])).tolist()
    out.append(d)
(p/'refine.json').write_text(json.dumps(out))
