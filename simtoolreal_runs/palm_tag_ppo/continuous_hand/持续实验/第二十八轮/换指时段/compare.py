import json
from pathlib import Path
import numpy as np
folder=Path(__file__).resolve().parent
reports=[json.loads((folder/f'fusion_localrate26_{label}_strokes.json').read_text()) for label in 'AB']
assert [r['seed'] for r in reports]==[275913,689174]
rng=np.random.default_rng(735186)
rows={}
for k in ['net','forward','reverse','slow_fraction','worst_window']:
    values=[np.array([[x[k] for x in r['arms'][name]] for name in ['rate110_original','rate110_opposite']]) for r in reports]
    diffs=[v[1]-v[0] for v in values]
    draws=sum(rng.choice(d,(12000,len(d))).sum(1) for d in diffs)/sum(map(len,diffs))
    rows[k]=dict(mean=np.concatenate(values,axis=1).mean(1).tolist(),paired_mean_gain=np.concatenate(diffs).mean(),
                 ci=np.quantile(draws,[.025,.975]).tolist())
out=dict(seeds=[r['seed'] for r in reports],coheld_by_seed=[len(r['trials']) for r in reports],start_seconds=12.4,rows=rows)
(folder/'加速下错开半周期两批.json').write_text(json.dumps(out,indent=2,allow_nan=False))
print(out)
