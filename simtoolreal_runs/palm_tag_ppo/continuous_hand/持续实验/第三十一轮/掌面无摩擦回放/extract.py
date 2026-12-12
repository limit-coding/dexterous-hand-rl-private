"""Select the upper median by net rotation among all passing frictionless trials in batch A."""
from pathlib import Path
import json
import numpy as np

stem = Path('run/fusion_friction31_A')
r = json.loads(stem.with_suffix('.json').read_text())
names = [row['condition'] for row in r['rows']]
i, k = (names.index(n) for n in ['normal_only','dual_normal'])
row = r['rows'][i]
assert row['palm_mu'] == 0 and row['cube_mu_at_palm'] == 0 and row['palm_support']
cohort = sorted((v,j) for j,v in enumerate(row['turns']) if row['passed'][j])
net, trial = cohort[len(cohort)//2]
with np.load(str(stem)+'_successful_replay.npz') as z:
    j = np.flatnonzero((z['arms']=='normal_only')&(z['trials']==trial)).item()
    selected = {key:z[key][:,j] for key in ['pose','joints','forces']}
with np.load(str(stem)+'_initial.npz') as z:
    for key in ['pose','joints']:
        np.testing.assert_array_equal(z[key][i,trial],z[key][k,trial])
with np.load(str(stem)+'_trace.npz') as z:
    stored=z['pose']
    ids=z['layout']
    np.testing.assert_allclose(stored[:,ids[i,trial]],selected['pose'],atol=1.e-7)
    selected['normal_pose']=stored[:,ids[k,trial]]
assert r['rows'][k]['passed'][trial] or not r['rows'][k]['drops'][trial] or r['rows'][k]['first_drop_tick'][trial]>0
np.savez_compressed('run/fusion_friction31_example.npz',seed=r['seed'],trial=trial,n=r['n'],n_pass=len(cohort),
                    turns=net,normal_drop=r['rows'][k]['first_drop_tick'][trial],**selected)
