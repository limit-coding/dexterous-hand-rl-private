"""Extract the preselected representative from the original uninterrupted 50Hz trajectory."""
from pathlib import Path
import json
import numpy as np

def extract():
    src=Path('run/fusion_guardlong24_968243_successful_replay.npz')
    rep=json.loads(src.with_name('fusion_guardlong24_968243.json').read_text())
    with np.load(src) as z:
        assert int(z['seed'])==rep['seed']==968243
        row=next(r for r in rep['rows'] if r['condition']=='guard_scan')
        np.testing.assert_array_equal(np.where(row['passed'])[0],z['trials'])
        idx=np.flatnonzero((z['trials']==6)&(z['arms']=='guard_scan')).item()
        fields={k:z[k][:,idx] for k in ['pose','forces','joints']}
    assert all(len(a)==9000 for a in fields.values())
    np.savez_compressed('run/fusion_film31_180s.npz',seed=rep['seed'],trial=6,**fields)
if __name__=='__main__':
    extract()
