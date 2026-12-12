"""Reconstruct completed, past 2 s angular progress in the world frame from cube poses."""
import sys
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def prepare(base):
    record = json.loads(base.with_suffix('.json').read_text())
    steps,n = record['steps'],record['n']
    with np.load(base.with_name(base.stem+'_decisions.npz')) as z:
        x,ticks,end,layout = (z[k] for k in ('x','ticks','first_end','layout'))
        seed,sha = int(z['seed']),str(z['sha256'])
    assert (seed,sha) == (record['seed'],record['checkpoint_sha256'])
    np.testing.assert_array_equal(ticks,np.arange(30,steps,5))
    names = [r['condition'] for r in record['rows']]
    assert layout.shape==(len(names),n) and x.shape==(len(ticks),layout.size,37)
    assert np.isfinite(x).all() and end.shape==(layout.size,)
    with np.load(base.with_name(base.stem+'_trace.npz')) as z:
        np.testing.assert_array_equal(z['layout'],layout)
        np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,steps+1))
        pose=z['pose']
    take=np.flatnonzero((ticks>=130)&(ticks%10==0))
    target=np.zeros((len(take),layout.size))
    for start in range(0,layout.size,24):
        indices=layout.ravel()[start:start+24]
        q=np.concatenate([np.tile([0.,0.,0.,1.],(1,len(indices),1)),pose[:,indices,3:]])
        r=Rotation.from_quat(q.reshape(-1,4))
        dx=np.rad2deg((r[len(indices):]*r[:-len(indices)].inv()).as_rotvec()[:,0]).reshape(steps,-1)
        cum=np.concatenate((np.zeros((1,len(indices))),dx.cumsum(0)))
        span=cum[100:]-cum[:-100]
        slots=np.arange(start,start+len(indices))
        alive=end[slots]<0
        turns=np.concatenate([row['turns'] for row in record['rows']])
        floor=np.concatenate([row['min2'] for row in record['rows']])
        np.testing.assert_allclose(cum[-1,alive]/360,turns[slots[alive]],atol=.002)
        np.testing.assert_allclose(span[:,alive].min(0),floor[slots[alive]],atol=.02)
        target[:,slots]=span[ticks[take]-100]
    # The actor runs before the next simulation step. A completed window ends at tick t.
    valid=(end[None,:]<0)|(end[None,:]>ticks[take,None])
    output=base.with_name(base.stem+'_past2.npz')
    tmp=output.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,x=x,ticks=ticks,take=take,valid=valid,target=target.astype('f4'),
                            seed=seed,sha256=sha,n=n,names=names)
    tmp.replace(output)
    print(seed,names,int(valid.sum()),flush=True)


if __name__=='__main__':
    prepare(Path(sys.argv[1]))
