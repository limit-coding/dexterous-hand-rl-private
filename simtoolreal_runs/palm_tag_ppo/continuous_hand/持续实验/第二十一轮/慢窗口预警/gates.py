"""Measure the first observable continuity or drop failure, including all starts."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def analyze(path):
    report=json.loads(path.read_text())
    n=report['n']
    assert report['steps']==3000 and not any(any(r['invalid']) for r in report['rows'])
    center=np.asarray(json.loads((Path(os.environ['GMH15_PAD_ASSETS'])/'control.json').read_text())['cube_position'])
    with np.load(path.with_name(path.stem+'_trace.npz')) as saved:
        np.testing.assert_array_equal(saved['pose_ticks'],np.arange(1,3001))
        pose,layout=saved['pose'],saved['layout']
    rows=[]
    for row,ids in zip(report['rows'],layout):
        xyz=pose[:,ids,:3]
        gone=(np.linalg.norm(xyz-center,axis=2)>.11)|(xyz[:,:,2]<.18)
        drop=np.where(gone.any(0),gone.argmax(0)+1,3001)
        np.testing.assert_array_equal(drop<=3000,row['drops'])
        first=[]
        for batch in np.array_split(ids,max(1,len(ids)//16)):
            m=len(batch)
            q=np.vstack((np.tile([0.,0.,0.,1.],(1,m,1)),pose[:,batch,3:]))
            rot=Rotation.from_quat(q.reshape(-1,4))
            dx=np.rad2deg((rot[m:]*rot[:-m].inv()).as_rotvec()[:,0]).reshape(3000,m)
            total=np.vstack((np.zeros(m),dx.cumsum(0)))
            bad=(total[100:]-total[:-100])<15
            first.extend(np.where(bad.any(0),bad.argmax(0)+100,3001))
        slow=np.array(first)
        passed=np.array(row['passed'])
        qualified=(drop>3000)&(slow>3000)
        np.testing.assert_array_equal(qualified,~np.array(row['drops'])&(np.asarray(row['min2'])>=15))
        np.testing.assert_array_equal(passed,qualified&(np.asarray(row['turns'])>=6)&(np.asarray(row['last10'])>=1))
        gates=[]
        for tick in (210,400,600,1000,3000):
            retained=(drop>tick)&(slow>tick)
            assert np.all(~passed|retained)
            later_drop=retained&(drop<=3000)
            later_slow=retained&(drop>3000)&(slow<=3000)
            other=retained&qualified&~passed
            assert int(retained.sum())==int(passed.sum()+later_drop.sum()+later_slow.sum()+other.sum())
            gates.append(dict(time_s=tick*.02,remaining=int(retained.sum()),eventual_pass=int(passed.sum()),
                              later_drop=int(later_drop.sum()),later_slow_without_drop=int(later_slow.sum()),
                              only_turn_or_tail=int(other.sum())))
        rows.append(dict(condition=row['condition'],first_drop_tick=drop.tolist(),first_slow_end_tick=slow.tolist(),gates=gates))
    out=path.with_name(path.stem+'_gates.json')
    out.write_text(json.dumps(dict(seed=report['seed'],n=n,rows=rows),indent=2))
    print([(r['condition'],r['gates'][2]) for r in rows],flush=True)


if __name__=='__main__':
    analyze(Path(sys.argv[1]))
