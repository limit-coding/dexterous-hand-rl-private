from pathlib import Path
import json
import numpy as np
p=Path(__file__).resolve().parent
source=json.loads((p/'refine_result.json').read_text())['rows']
top=sorted(source,key=lambda r:(r['passed'],-r['drops'],r['median_min_2s_deg']),reverse=True)[:5]
rng=np.random.default_rng(95023)
models=[]
for i in range(100):
    parent=top[i%len(top)]['design']
    scale=rng.uniform(.03,.13)
    K=rng.normal(size=(3,7))*scale
    K[:,[0,4,6]]=0
    K[:,3]*=.5
    if i<5: K[:]=0
    models.append(dict(parent,center_gain=K.ravel().tolist()))
(p/'center.json').write_text(json.dumps(models))
