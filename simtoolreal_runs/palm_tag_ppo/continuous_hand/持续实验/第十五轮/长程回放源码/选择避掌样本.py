"""Select the median-turn successful replay among trajectories with a verified 1 mm gap."""
import json
from pathlib import Path
import sys
import numpy as np

base=Path(sys.argv[1])
out=Path(sys.argv[2])
out.mkdir(parents=True,exist_ok=True)
report=json.loads(base.with_suffix('.json').read_text())
row=next(r for r in report['rows'] if r['condition']=='cycle_1')
archive=base.with_name(base.name+'_successful_replay.npz')
gap=json.loads(archive.with_name(archive.stem+'_clearance.json').read_text())
with np.load(archive) as z:
    ids=z['trials']
    np.testing.assert_array_equal(ids,np.flatnonzero(row['passed']))
    np.testing.assert_array_equal(ids,gap['trials'])
    np.testing.assert_array_equal(z['arms'],np.repeat('cycle_1',len(ids)))
    clearance=np.array(gap['minimum_mm'])
    eligible=np.flatnonzero(clearance>1.)
    metrics=dict(n=report['n'],cohort_passed=len(ids),all_frames_above_1mm=len(eligible))
    (out/'全组间隙.json').write_text(json.dumps(metrics,indent=2))
    if len(eligible):
        turns=np.array(row['turns'])[ids[eligible]]
        index=int(eligible[np.abs(turns-np.median(turns)).argmin()])
        trial=int(ids[index])
        stem=out/'避掌轨迹'
        np.savez_compressed(stem.with_suffix('.npz'),**{k:z[k][:,index:index+1] for k in ('pose','joints','forces')})
        stats={k:[row[k][trial]] for k in ('passed','turns','min2','last10')}
        note=dict(**metrics,condition='cycle_1_pad_quantized',results={'cycle_1_pad_quantized':stats},
                  seed=report['seed'],original_trial=trial,min_gap_mm=clearance[index],
                  force_channel='actor_held_five_magnitudes_N')
        stem.with_suffix('.json').write_text(json.dumps(note,indent=2))
        print(note)
