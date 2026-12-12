"""Measure release settling and the first active stroke from the exact initial cube pose."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def review(p):
    source=json.loads(p.read_text())
    with np.load(p.with_name(p.stem+'_initial.npz')) as initial,np.load(p.with_name(p.stem+'_trace.npz')) as archive:
        pose,layout=archive['pose'],archive['layout']
        reset=initial['pose']
        np.testing.assert_array_equal(initial['layout'],layout)
        np.testing.assert_array_equal(archive['pose_ticks'],np.arange(1,len(pose)+1))
    groups=[]
    for i,row in enumerate(source['rows']):
        trials=pose[:,layout[i]]
        q0=Rotation.from_quat(reset[i,:,3:]).inv()
        summary=[]
        for tick in (1,5,15,30,40,50,60):
            displacement=(trials[tick-1,:,:3]-reset[i,:,:3])*1000
            rotation=np.rad2deg((Rotation.from_quat(trials[tick-1,:,3:])*q0).magnitude())
            summary.append(dict(tick=tick,translation_mm=np.linalg.norm(displacement,axis=1).tolist(),
                                y_mm=displacement[:,1].tolist(),angle_deg=rotation.tolist()))
        groups.append(dict(condition=row['condition'],samples=summary,drops=row['drops'],passed=row['passed']))
    return dict(seed=source['seed'],rows=groups)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    a=p.parse_args()
    a.report.with_name(a.report.stem+'_entry.json').write_text(json.dumps(review(a.report),allow_nan=False))
