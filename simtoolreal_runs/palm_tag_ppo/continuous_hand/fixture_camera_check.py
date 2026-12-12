"""Measure visibility and pose error from rendered pixels at actual pre-release poses."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from replay import PalmCamera,external_frame


def check(path):
    root=Path(__file__).resolve().parents[3]
    args=(root/'simtoolreal/assets/gmh15',root/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json')
    palm,external=PalmCamera(*args),PalmCamera(*args)
    external.external.lookat[:]=[.004,.132,.285]
    external.external.distance,external.external.azimuth,external.external.elevation=.31,20,-37
    with np.load(path) as z:
        poses,joints,settings,seed=[z[k] for k in ('pose','joints','offset_xyz_mm','seed')]
    results=[]
    for ps,qs,shift in zip(poses,joints,settings):
        for cam in (palm,external):
            errors=[]
            missing=[]
            for index,(p,h) in enumerate(zip(ps,qs)):
                image=cam.rgb(h,p[:3],p[3:]) if cam is palm else external_frame(cam,h,p)
                fix,_=cam.estimate(image)
                if fix is None:
                    missing.append(index)
                else:
                    pos=1000*np.linalg.norm(fix[:3]-p[:3])
                    angle=np.rad2deg((Rotation.from_quat(fix[3:])*Rotation.from_quat(p[3:]).inv()).magnitude())
                    errors.append((pos,angle))
            err=np.array(errors,dtype=float).reshape(-1,2)
            results.append(dict(shift_mm=shift.tolist(),camera='palm' if cam is palm else 'external',
                                n=len(ps),estimated=len(err),missing_trials=missing,
                                median_mm_deg=np.median(err,axis=0).tolist() if len(err) else None,
                                p90_mm_deg=np.quantile(err,.9,axis=0).tolist() if len(err) else None,
                                within_1mm_2deg=int(((err[:,0]<=1)&(err[:,1]<=2)).sum())))
    palm.renderer.close()
    external.renderer.close()
    return dict(seed=int(seed),source=path.name,rows=results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    r=check(a.input)
    a.out.write_text(json.dumps(r,indent=2,allow_nan=False))
    print([(v['shift_mm'],v['camera'],v['estimated'],v['n'],v['p90_mm_deg']) for v in r['rows']])
