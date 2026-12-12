import json
from pathlib import Path
import numpy as np
folder=Path(__file__).resolve().parent
reports=[json.loads((folder/f'fusion_rate23_{label}_strokes.json').read_text()) for label in 'AB']
assert [r['seed'] for r in reports]==[591826,324785]
rng=np.random.default_rng(735186)
rows={}
for k in ['net','forward','reverse','slow_fraction','worst_window']:
    values=[np.array([[x[k] for x in r['arms'][name]] for name in ['pad5_rate100','pad5_rate110']]) for r in reports]
    diffs=[v[1]-v[0] for v in values]
    draws=sum(rng.choice(d,(12000,len(d))).sum(1) for d in diffs)/sum(map(len,diffs))
    rows[k]=dict(mean=np.concatenate(values,axis=1).mean(1).tolist(),paired_mean_gain=np.concatenate(diffs).mean(),
                 ci=np.quantile(draws,[.025,.975]).tolist())
out=dict(seeds=[r['seed'] for r in reports],coheld_by_seed=[len(r['trials']) for r in reports],start_seconds=12.4,rows=rows)
(folder/'中摩擦后段拨动分解两批.json').write_text(json.dumps(out,indent=2,allow_nan=False))
print(out)
