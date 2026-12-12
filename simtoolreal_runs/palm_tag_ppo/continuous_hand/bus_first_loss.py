"""Use full poses to attribute each lane's first irreversible one-minute failure."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def summarize(path):
    report=json.loads(path.read_text())
    rows = report.get('rows',report.get('ranking'))
    with np.load(path.with_name(path.stem+'_trace.npz')) as z:
        pose,layout=z['pose'],z['layout']
        np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,3001))
    center=np.array([.0038251280957919973,.13162714027292205,.2854683580897926])
    results=[]
    for k,(row,lanes) in enumerate(zip(rows,layout)):
        p=pose[:,lanes]
        escaped=(np.linalg.norm(p[:,:,:3]-center,axis=2)>.11)|(p[:,:,2]<.18)
        np.testing.assert_array_equal(escaped.any(0),row['drops'])
        assert not any(row['invalid'])
        q=Rotation.from_quat(p[:,:,3:].reshape(-1,4))
        prev=Rotation.concatenate([Rotation.identity(len(lanes)),q[:-len(lanes)]])
        dx=(q*prev.inv()).as_rotvec().reshape(3000,len(lanes),3)[:,:,0]
        cum=np.vstack((np.zeros(len(lanes)),np.cumsum(dx,axis=0)))
        slow=np.rad2deg(cum[100:]-cum[:-100]) < 15.
        drop=np.where(escaped.any(0),1+escaped.argmax(0),3001)
        loss=np.where(slow.any(0),100+slow.argmax(0),3001)
        slow_first=(loss<drop)&(loss<=3000)
        drop_first=(drop<=loss)&(drop<=3000)
        final_only=(loss==3001)&(drop==3001)&~np.asarray(row['passed'])
        passed=np.asarray(row['passed'])
        np.testing.assert_array_equal((slow_first.astype(int)+drop_first+final_only+passed),1)
        assert not np.any(final_only & (np.asarray(row['turns'])>=6)&(np.asarray(row['last10'])>=1))
        # End tick of the rolling 2-second window. Ties go to the physical drop.
        failtick=np.minimum(drop,loss)
        cuts=np.array([0,150,250,500,3000])
        def counts(mask):
            return [int(np.sum(mask & (failtick>a) & (failtick<=b))) for a,b in zip(cuts,cuts[1:])]
        results.append(dict(condition=row.get('condition',str(k)),passed=int(passed.sum()),
                            first_slow=counts(slow_first),first_drop=counts(drop_first),
                            endpoint_only=int(final_only.sum()),drops_after_slow=int((slow_first & (drop<=3000)).sum()),
                            drops_by_5s=int((drop<=250).sum()),
                            drop_tick=np.where(drop<=3000,drop,-1).tolist(),
                            first_slow_tick=np.where(loss<drop,loss,-1).tolist()))
    result=dict(seed=report['seed'],n=report['n'],window_edges_s=[0,3,5,10,60],rows=results)
    path.with_name(path.stem+'_first_loss.json').write_text(json.dumps(result,indent=2))
    print([(r['condition'],r['passed'],r['first_slow'],r['first_drop']) for r in results])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    summarize(p.parse_args().path)
