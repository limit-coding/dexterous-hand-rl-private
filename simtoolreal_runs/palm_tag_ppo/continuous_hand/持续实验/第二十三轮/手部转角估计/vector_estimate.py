"""Compare matched hand observers with identical rolling windows and independent starts."""
from pathlib import Path
import numpy as np

from estimate import features,read

KINDS=('encoder','fused','vector')


def read_vectors(path):
    data=read(path)
    sidecar=path.with_name(path.name.replace('_past2.npz','_vectors.npz'))
    with np.load(sidecar) as z:
        np.testing.assert_array_equal(z['ticks'],data['ticks'])
        np.testing.assert_array_equal(z['names'],data['names'])
        assert int(z['seed'])==int(data['seed']) and str(z['sha256'])==str(data['sha256'])
        v=z['vector']
    assert v.shape==data['x'].shape[:2]+(5,3)
    norm=np.linalg.norm(v,axis=-1,keepdims=True)
    expected=np.log1p(norm.clip(max=20))
    np.testing.assert_allclose(expected[:,:,:,0],data['x'][:,:,14:19],atol=2.e-5)
    # Signed axes, with exactly the same clipped/log-compressed magnitude already given to the actor.
    data['vector']=v*(expected/np.maximum(norm,1.e-8))
    return data


def directional_features(data,kind):
    if kind!='vector':
        return features(data,kind)
    basic=features(data,'fused')
    v=data['vector'].reshape(*data['x'].shape[:2],15)
    cols=[basic]
    for offset in (15,10,5,0):
        window=np.stack([v[data['take']-offset-i] for i in range(5)])
        cols.extend((window.mean(0),window.std(0)))
    return np.concatenate(cols,axis=-1)
