"""Attribute 100 ms reverse displacement to nominal cycle phase on the common surviving starts."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def clock(report,rate,p):
    phase=np.float32(float(p[8])+report['frozen_entry'][1])
    hz=np.float32(report['base_hz'])
    assert abs(hz-p[0])<1.e-6
    start=np.float32(p[7]+report['frozen_entry'][0])
    output=[]
    for t in range(3000):
        output.append(phase)
        blend=min(1.,max(0.,(t-600)/20.))
        ratio=np.float32(1)+np.float32(blend)*(np.float32(rate)-np.float32(1))
        if t>=30 and (t-30)*.02>=start:
            phase+=np.float32(.02)*(hz*ratio)
    return np.array(output)


def analyze(path):
    report=json.loads(path.read_text())
    p=json.loads((path.parent/'rhythm_a7.json').read_text())[0]['params']
    with np.load(path.with_name(path.stem+'_trace.npz')) as z:
        np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,3001))
        layout,pose=z['layout'],z['pose']
    idx=[next(i for i,r in enumerate(report['rows']) if r['condition']==key) for key in ('pad5_rate100','pad5_rate110')]
    rows=[report['rows'][i] for i in idx]
    active=np.ones(report['n'],bool)
    for r in rows:
        active &= ~(np.asarray(r['invalid'])|np.asarray(r['drops']))
    trials=np.flatnonzero(active)
    out=[]
    for i,r in zip(idx,rows):
        rate=r['rate_factor']
        phase=clock(report,rate,p)
        # Assign displacement over five physics steps to the command phase at the middle step.
        phase_id=np.floor(8*(phase[622::5]%1)).astype(int)
        exposure=np.bincount(phase_id,minlength=8)
        assert exposure.sum()==476 and exposure.min()>45
        reverse=[]
        forward=[]
        for trial in trials:
            rot=Rotation.from_quat(np.vstack(([0.,0.,0.,1.],pose[:,layout[i,trial],3:])))
            dx=np.rad2deg((rot[1:]*rot[:-1].inv()).as_rotvec()[:,0])
            np.testing.assert_allclose(dx.sum()/360,r['turns'][trial],atol=.002)
            block=dx[620:].reshape(-1,5).sum(1)
            positive=np.bincount(phase_id,weights=np.maximum(block,0),minlength=8)
            negative=np.bincount(phase_id,weights=np.maximum(-block,0),minlength=8)
            np.testing.assert_allclose(positive.sum()-negative.sum(),dx[620:].sum(),atol=1e-5)
            reverse.append(negative.tolist())
            forward.append(positive.tolist())
        out.append(dict(rate=rate,frames=exposure.tolist(),reverse_deg=reverse,forward_deg=forward))
    dest=path.with_name(path.stem+'_phasebins.json')
    dest.write_text(json.dumps(dict(seed=report['seed'],trials=trials.tolist(),rows=out),allow_nan=False))
if __name__=='__main__':
    analyze(Path(sys.argv[1]))
