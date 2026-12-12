import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation


def measure(path):
    r=json.loads(path.read_text())
    gates=json.loads(path.with_name(path.stem+'_gates.json').read_text())
    assert gates['seed']==r['seed'] and r['steps']==3000
    with np.load(path.with_name(path.stem+'_trace.npz')) as z:
        np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,3001))
        pose,layout=z['pose'],z['layout']
    results=[]
    for row,gate,group in zip(r['rows'],gates['rows'],layout):
        assert row['condition']==gate['condition'] and not any(row['invalid'])
        held=~np.asarray(row['drops'])
        qualified=(np.asarray(gate['first_drop_tick'])>600)&(np.asarray(gate['first_slow_end_tick'])>600)
        qualifies_late=np.zeros(r['n'],bool)
        for i in np.flatnonzero(held):
            q=Rotation.from_quat(np.vstack(([0.,0.,0.,1.],pose[:,group[i],3:])))
            rot=np.r_[0,np.rad2deg((q[1:]*q[:-1].inv()).as_rotvec()[:,0]).cumsum()]
            window=rot[100:]-rot[:-100]
            np.testing.assert_allclose(rot[-1]/360,row['turns'][i],atol=.002)
            np.testing.assert_allclose(window.min(),row['min2'][i],atol=.02)
            qualifies_late[i]=(rot[-1]-rot[600]>=4.8*360 and window[600:].min()>=15.
                               and rot[-1]-rot[-501]>=360)
        results.append(dict(condition=row['condition'],first12_qualified=qualified.tolist(),
                            qualified_late48=qualifies_late.tolist()))
    out=path.with_name(path.stem+'_late.json')
    tmp=out.with_suffix('.partial')
    tmp.write_text(json.dumps(dict(rows=results,seed=r['seed']),allow_nan=False))
    tmp.replace(out)


if __name__=='__main__':
    measure(Path(sys.argv[1]))
