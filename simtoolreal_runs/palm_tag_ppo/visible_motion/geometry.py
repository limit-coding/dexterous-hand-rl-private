"""Optical screen only: counterfactual cube poses with recorded hand joints/centres."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.spatial.transform import Rotation as R
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from camera import PalmCamera
root=here.parents[2]
cam=PalmCamera(root/'simtoolreal/assets/gmh15',root/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json')
z=np.load(sys.argv[1])
poses=z['poses']
def score(lanes,frames,scale,center,tilt,forward):
    per=[]
    for lane in lanes:
        ok=[]
        for t in frames:
            q=poses[t,lane]
            ori=R.from_quat(q[[19,20,21,18]])
            # Preserve off-axis tilt of the recorded pose; rescale only its world-X twist.
            twist=(np.rad2deg(2*np.arctan2(q[19],q[18]))+180)%360-180
            correction=R.from_euler('x',center+(scale-1)*twist,degrees=True)
            r=R.from_euler('y',tilt,degrees=True)*correction*ori
            pos=q[15:18]+cam.cam_rot[:,2]*forward*.001
            image=cam.rgb(q[:15],pos,r.as_quat())
            measure,_=cam.estimate(image)
            ok.append(measure is not None)
        per.append(float(np.mean(ok)))
    return dict(scale=scale,center_deg=center,tilt_y_deg=tilt,forward_mm=forward,rate=float(np.mean(per)),lanes=per)
rows=[]
for params in [(1,0,0,0),(.5,0,0,0),(.5,-10,0,0),(.5,10,0,0),(.5,0,-12,0),(.5,0,12,0),(.5,0,0,5),(.5,-10,0,5),(.5,10,0,5)]:
    rows.append(score([0,1],range(0,128,4),*params))
    print(rows[-1],flush=True)
best=max(rows[1:],key=lambda r:r['rate'])
tests=[]
for row in [rows[0],rows[1],best]:
    tests.append(score([2,3,4,5],range(0,125,2),*[row[k] for k in ('scale','center_deg','tilt_y_deg','forward_mm')]))
out=dict(screen=rows,selected=best,heldout=tests)
(here/'geometry.json').write_text(json.dumps(out,indent=2))
print(tests,flush=True)
cam.renderer.close()
