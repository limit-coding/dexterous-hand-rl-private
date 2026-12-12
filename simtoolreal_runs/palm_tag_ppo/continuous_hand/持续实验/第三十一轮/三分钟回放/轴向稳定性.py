"""Characterize wobble in the two published examples using world coordinates."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
here=Path(__file__).resolve().parent
def measure(p):
    # World-axis angular increments; body X starts aligned with world X at the fixture.
    rot=Rotation.from_quat(np.vstack(([0,0,0,1],p[:,3:7])))
    dx=(rot[1:]*rot[:-1].inv()).as_rotvec()
    tilt=np.rad2deg(np.arccos(np.clip(rot.apply([1,0,0])[:,0],-1.,1.)))
    # Compare settled 100-ms *net rotation vectors*, retaining active strokes.
    at=rot[600::5]
    vec=np.rad2deg((at[1:]*at[:-1].inv()).as_rotvec())
    forward=vec[:,0]>1
    angle=np.rad2deg(np.arctan2(np.linalg.norm(vec[forward,1:],axis=1),vec[forward,0]))
    return dict(net_world_x_turns=dx[:,0].sum()/(2*np.pi),first_frame_body_x_angle_deg=tilt[1],
        settled_body_x_angle_p50_p95_max_deg=np.quantile(tilt[600:],[.5,.95,1]).tolist(),
        forward_windows=len(angle),settled_forward_stroke_axis_p50_p95_deg=np.quantile(angle,[.5,.95]).tolist())
sources=[(here/'fusion_film31_180s.npz','guard180'),(here.parent/'掌面无摩擦回放/fusion_friction31_example.npz','frictionless60')]
out={}
for path,key in sources:
    with np.load(path) as z:
        out[key]=measure(z['pose'])
        assert abs(out[key]['net_world_x_turns']-[21.4135,6.9374][key=='frictionless60'])<.003
        if key=='frictionless60':
            out['normal_same_start_60']=measure(z['normal_pose'])
(here.parent/'视频回合的轴向稳定性.json').write_text(json.dumps(out,indent=2,allow_nan=False))
print(out)
