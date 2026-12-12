"""Extract the median-turn trial among confirmed full-duration clearance successes."""
import argparse
import json
from pathlib import Path
import numpy as np

def extract(base,selection,out):
    d=json.loads(base.with_suffix('.json').read_text())
    g=json.loads(selection.read_text())
    arm=next(r for r in d['rows'] if r['condition']=='free_1')
    ids=np.array(g['trials'],int)
    names=np.array(g['arms'])
    mask=names=='free_1'
    np.testing.assert_array_equal(np.sort(ids[mask]),np.flatnonzero(arm['passed']))
    gap=np.asarray(g['minimum_mm'])
    k=mask&(gap>1)
    good=ids[k]
    if len(good)==0:
        return
    turns=np.asarray(arm['turns'])[good]
    lane=int(np.abs(turns-np.median(turns)).argmin())
    trial=int(good[lane])
    with np.load(base.with_name(base.stem+'_successful_replay.npz')) as z:
        np.testing.assert_array_equal(z['trials'],np.flatnonzero(arm['passed']))
        assert int(z['seed'])==g['seed']==d['seed']
        index,=np.flatnonzero(z['trials']==trial)
        assert z['arms'][index]=='free_1'
        np.savez_compressed(out.with_suffix('.npz'),**{key:z[key][:,index:index+1] for key in ['pose','joints','forces']})
    score={key:[arm[key][trial]] for key in ['passed','turns','last10','min2']}
    meta=dict(seed=d['seed'],condition='free_1',n=d['n'],original_trial=trial,
              cohort_passed=int(sum(arm['passed'])),all_frames_clear=int(k.sum()),
              min_gap_mm=gap[k][lane],results={'free_1':score},force_channel='actor_held_five_magnitudes_N')
    out.with_suffix('.json').write_text(json.dumps(meta))
    print(meta)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['base','selection','out']:
        p.add_argument(name,type=Path)
    a=p.parse_args()
    extract(a.base,a.selection,a.out)
