"""Read a finished physics trace, render a fixed second view, and measure from its pixels."""
from pathlib import Path
import json
import argparse
import sys
import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from camera import PalmCamera


def external_frame(cam, joints, pose):
    cam.data.qpos[cam.joints] = joints
    cam.data.qpos[cam.cube:cam.cube+7] = pose[[0,1,2,6,3,4,5]]
    mujoco.mj_forward(cam.model,cam.data)
    cam.renderer.update_scene(cam.data,camera=cam.external)
    left,right = cam.renderer.scene.camera
    cam.cam_pos = (left.pos+right.pos)*.5
    forward = left.forward/np.linalg.norm(left.forward)
    up = left.up/np.linalg.norm(left.up)
    cam.cam_rot = np.column_stack((np.cross(forward,up),-up,forward))
    f = 480*left.frustum_near/(left.frustum_top-left.frustum_bottom)
    cam.K = np.array([[f,0,319.5],[0,f,239.5],[0,0,1.]])
    return cam.renderer.render()


def review(tr, assets, layout, out):
    cv2.setNumThreads(1)
    cam = PalmCamera(assets,layout)
    cam.external.lookat[:] = [.004,.132,.285]
    cam.external.distance,cam.external.azimuth,cam.external.elevation = .31, 20, -37
    frames = np.arange(0,len(tr['act']),4)
    indices = np.arange(tr['act'].shape[1]//2,tr['act'].shape[1])
    fixes = np.full((len(frames),len(indices),7),np.nan)
    for i,t in enumerate(frames):
        for col,j in enumerate(indices):
            if tr['active'][t,j]:
                rgb = external_frame(cam,tr['joints'][t,j],tr['pose'][t,j])
                fix,_ = cam.estimate(rgb)
                if fix is not None:
                    fixes[i,col] = fix
    cam.renderer.close()
    selection = np.ix_(frames,indices)
    valid = np.isfinite(fixes[:,:,0])
    live = tr['active'][selection]
    blind = live & ~np.isfinite(tr['fix'][selection][:,:,0])
    truth = tr['pose'][selection]
    def angles(a,b):
        return np.degrees((R.from_quat(a).inv()*R.from_quat(b)).magnitude())
    errors = angles(fixes[valid,3:],truth[valid,3:]) if valid.any() else []
    intervals=[]
    for col,j in enumerate(indices):
        edges=np.diff(np.r_[False,blind[:,col],False].astype(int))
        for lo,end in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            # No interpolation over an external-camera outage.
            record=dict(trial_column=int(j),start_s=round(float(frames[lo])*.02,2),
                        duration_s=round((end-lo)*.08,2), net_x_deg=None, hand_change=None)
            if end-lo>=2 and valid[lo:end,col].all():
                dq=R.from_quat(fixes[end-1,col,3:])*R.from_quat(fixes[lo,col,3:]).inv()
                x,_,_,w=dq.as_quat()
                record['net_x_deg']=float((np.degrees(2*np.arctan2(x,w))+180)%360-180)
                record['hand_change']=float(np.ptp(tr['encoder'][frames[lo]:frames[end-1]+1,j]*.5,axis=0).max())
            intervals.append(record)
    report=dict(trials=len(indices),live_frames=int(live.sum()),external_valid=int(valid.sum()),
                palm_blind=int(blind.sum()),external_valid_while_palm_blind=int((blind&valid).sum()),
                orientation_error_deg_median=float(np.median(errors)) if len(errors) else None,
                orientation_error_deg_p95=float(np.percentile(errors,95)) if len(errors) else None,
                palm_blind_intervals=intervals)
    (out/'external.json').write_text(json.dumps(report,indent=2))
    np.savez_compressed(out/'external_fixes.npz',frames=frames,indices=indices,fixes=fixes)
    print({k:v for k,v in report.items() if k!='palm_blind_intervals'},flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--assets',default='/tmp/lc_gmh15/code/assets/gmh15')
    parser.add_argument('--layout',default=here.parent/'yellow_tags_54mm.json')
    args=parser.parse_args()
    out=here/'pilot'
    with np.load(out/'paired_trace.npz') as archive:
        trajectory = {k:archive[k] for k in ('act','pose','joints','active','fix','encoder')}
    review(trajectory,args.assets,args.layout,out)
