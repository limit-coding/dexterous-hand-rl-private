"""Audit motion quality over complete three-minute passes from original 50 Hz poses."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from stroke_smoothness import motion_metrics


def audit(path):
    r = json.loads(path.read_text())
    assert r['seconds'] == 180
    with np.load(path.with_name(path.name.replace('_180s.json','_trace.npz'))) as z:
        pose = z['pose']
        np.testing.assert_array_equal(z['layout'], r['layout'])
        np.testing.assert_array_equal(z['pose_ticks'], np.arange(1,9001))
    rows = []
    for (arm,radius), ids in zip(r['arms'], r['layout']):
        ids = np.asarray(ids)
        good = np.asarray(r['minutes'][-1]['cumulative_passed'])[ids]
        index = ids[good]
        row = dict(arm=arm,radius_mm=radius,passed=int(good.sum()),total=len(ids))
        if len(index):
            p = pose[:,index]
            q = p[:,:,3:].astype(float)
            rot = Rotation.from_quat(q.reshape(-1,4))
            prev = Rotation.concatenate([Rotation.identity(len(index)),rot[:-len(index)]])
            dx = (rot*prev.inv()).as_rotvec()[:,0].reshape(len(p),len(index))
            np.testing.assert_allclose(dx.sum(0)/(2*np.pi),np.asarray(r['minutes'][-1]['turns'])[index],atol=.02)
            q /= np.linalg.norm(q,axis=2,keepdims=True)
            tilt = np.rad2deg(2*np.arcsin(np.clip(np.linalg.norm(q[250:,:,1:3],axis=2),0,1)))
            values = motion_metrics(p)
            values.update(tilt_p95_deg=np.quantile(tilt,.95,axis=0),
                          within_30deg=(tilt<=30).mean(0))
            row['medians_over_passes'] = {k:float(np.median(v)) for k,v in values.items()}
            row['by_trial'] = {k:v.tolist() for k,v in values.items()}
            row['trial_indices'] = np.flatnonzero(good).tolist()
        rows.append(row)
    out = dict(seed=r['seed'],interval_s=[5.,180.],velocity_bin_s=.1,rows=rows)
    path.with_name(path.stem+'_motion.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print([(v['arm'],v['passed'],v.get('medians_over_passes',{})) for v in rows])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    audit(p.parse_args().report)
