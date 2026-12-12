"""Decompose medium-friction post-ramp motion for paired trajectories that both held the object."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

def run(path):
    r=json.loads(path.read_text())
    assert r['steps']==3000 and r['n']==128
    names=['rate110_original','rate110_opposite']
    with np.load(path.with_name(path.stem+'_trace.npz')) as saved:
        np.testing.assert_array_equal(saved['pose_ticks'],np.arange(1,3001))
        pose,layout=saved['pose'],saved['layout']
    indices=[next(i for i,a in enumerate(r['rows']) if a['condition']==name) for name in names]
    held=np.ones(r['n'],bool)
    for j in indices:
        row=r['rows'][j]
        held &= ~(np.asarray(row['invalid'])|np.asarray(row['drops']))
    trials=np.flatnonzero(held)
    output={}
    for name,j in zip(names,indices):
        metrics=[]
        for i in trials:
            q=Rotation.from_quat(np.vstack(([0.,0.,0.,1.],pose[:,layout[j,i],3:])))
            dx=np.rad2deg((q[1:]*q[:-1].inv()).as_rotvec()[:,0])
            np.testing.assert_allclose(dx.sum()/360,r['rows'][j]['turns'][i],atol=.002)
            dt=dx[620:].reshape(-1,5).sum(1)
            net=dt.sum()
            pos=dt.clip(min=0).sum()
            back=-dt.clip(max=0).sum()
            np.testing.assert_allclose(net,pos-back,atol=1.e-6)
            cum=np.r_[0,dx[620:].cumsum()]
            win=cum[100:]-cum[:-100]
            metrics.append(dict(net=net/(6*47.6),forward=pos/(6*47.6),reverse=back/(6*47.6),
                                slow_fraction=float(np.mean(win<15.)),worst_window=float(win.min())))
        output[name]=metrics
    path.with_name(path.stem+'_strokes.json').write_text(json.dumps(dict(seed=r['seed'],trials=trials.tolist(),arms=output),allow_nan=False))
if __name__=='__main__':
    run(Path(sys.argv[1]))
