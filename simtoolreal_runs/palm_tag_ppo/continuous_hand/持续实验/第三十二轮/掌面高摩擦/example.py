from pathlib import Path
import json,numpy as np
base=Path('run')
candidates=[]
for lab in 'AB':
    q=json.loads((base/('fusion_friction31_'+lab+'_quiet.json')).read_text())
    for j,row in enumerate(q['trials'][1]):
        if row['late_any']:
            candidates.append((row['late_first_start_s'],q['seed'],j,lab))
time,seed,j,lab=sorted(candidates)[len(candidates)//2]
p=base/('fusion_friction31_'+lab)
with np.load(str(p)+'_trace.npz') as z:
    pose=z['pose'][:,z['layout'][[1,2],j]]
r=json.loads(p.with_suffix('.json').read_text())
assert r['seed']==seed and len(candidates)==21
np.savez_compressed(base/'fusion_quiet32_example.npz',pose=pose,seed=seed,trial=j,at=time,
                    first_drop=[v['first_drop_tick'][j] for v in r['rows'][1:3]],cohort=len(candidates))
