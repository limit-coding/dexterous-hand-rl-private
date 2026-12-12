"""Re-render a frozen held-out trial. Both RGB observers have no path back to control."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'hand_only'))
from external_review import external_frame, PalmCamera

def replay(path,assets,layout,record=None):
    stats=json.loads((record or path.with_suffix('.json')).read_text())
    name,s=next(iter(stats['results'].items()))
    ok=np.flatnonzero(s['passed'])
    totals=np.array(s['turns'])
    lane=int(ok[np.abs(totals[ok]-np.median(totals[ok])).argmin()])
    with np.load(path.with_suffix('.npz')) as tr:
        pose=tr['pose'][:,lane]
        joints=tr['joints'][:,lane]
        force=tr['forces'][:,lane]
    palm=PalmCamera(assets,layout)
    ext=PalmCamera(assets,layout)
    ext.external.lookat[:]=[.004,.132,.285]
    ext.external.distance,ext.external.azimuth,ext.external.elevation=.31,20,-37
    rotation=R.from_quat(np.vstack([[0,0,0,1],pose[:,3:]]))
    inc=(rotation[1:]*rotation[:-1].inv()).as_rotvec()
    turns=inc[:,0].cumsum()/(2*np.pi)
    idx=np.arange(0,len(pose),4)
    out=path.parent
    movie=out/f'连续拨动{len(pose)/50:g}秒.mp4'
    proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x408','-r','12.5','-i','-','-c:v','libx264','-preset','veryfast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)],stdin=subprocess.PIPE)
    fixes=np.full((len(idx),2,7),np.nan)
    zero=[None,None]
    force_label = ('Touch inputs' if stats.get('force_channel') == 'actor_held_five_magnitudes_N'
                   else 'Loaded distal links')
    for k,t in enumerate(idx):
        p=pose[t]
        views=[]
        for j,(cam,image,label) in enumerate([(ext,external_frame(ext,joints[t],p),'External'),(palm,palm.rgb(joints[t],p[:3],p[3:]),'Palm')]):
            fix,found=cam.estimate(image)
            message='tag unavailable'
            if fix is not None:
                fixes[k,j]=fix
                measured=R.from_quat(fix[3:])
                if zero[j] is None:
                    zero[j]=measured
                rel=(measured*zero[j].inv()).as_quat()
                twist=(np.degrees(2*np.arctan2(rel[0],rel[3]))+180)%360-180
                message=f'tag X {twist:+.0f} deg (wrapped)'
            view=image.copy()
            for marker,c in found:
                cv2.polylines(view,[np.round(c).astype('int32')],True,(81,234,110),2)
            view=cv2.resize(view,(480,360))
            cv2.rectangle(view,(0,0),(480,28),(20,24,29),-1)
            cv2.putText(view,label+'   '+message,(10,20),0,.52,(230,230,230),1,cv2.LINE_AA)
            views.append(view)
        banner=np.full((48,960,3),27,np.uint8)
        line=f'GMH15   {((t+1)*.02):05.2f} s     Sim +X {turns[t]:5.2f} turns     {force_label} {sum(force[t]>.05)}/5'
        cv2.putText(banner,line,(12,31),0,.71,(235,235,235),1,cv2.LINE_AA)
        proc.stdin.write(np.vstack([np.hstack(views),banner]).tobytes())
    proc.stdin.close()
    if proc.wait()!=0:raise RuntimeError('video encoding failed')
    palm.renderer.close();ext.renderer.close()
    good=np.isfinite(fixes[:,:,0])
    result=dict(checkpoint=name,seed=stats['seed'],lane=lane,original_trial=stats.get('original_trial',lane),turns=float(totals[lane]),min_2s_deg=s['min2'][lane],
                last_10s_turns=s['last10'][lane],frames=len(idx),external_coverage=good[:,0].mean(),palm_coverage=good[:,1].mean(),
                measured_only_externally=int((good[:,0]&~good[:,1]).sum()),palm_missing=int((~good[:,1]).sum()),
                longest_palm_gap_s=float((np.diff(np.r_[-1,np.flatnonzero(good[:,1]),len(idx)])-1).max()*.08),
                with_two_or_more_fingertips=float(((force>.05).sum(1)>=2).mean()))
    for j,label in enumerate(['external','palm']):
        g=good[:,j]
        if g.any():
            err=(R.from_quat(fixes[g,j,3:])*R.from_quat(pose[idx[g],3:]).inv()).magnitude()
            result[label+'_median_pose_error_deg']=float(np.rad2deg(np.median(err)))
            result[label+'_p90_pose_error_deg']=float(np.rad2deg(np.quantile(err,.9)))
            offset=np.linalg.norm(fixes[g,j,:3]-pose[idx[g],:3],axis=-1)*1000.
            result[label+'_median_position_error_mm']=float(np.median(offset))
            result[label+'_p90_position_error_mm']=float(np.quantile(offset,.9))
            result[label+'_fraction_all_frames_under_10deg']=float(np.sum(np.rad2deg(err)<=10)/len(g))
        keep=good[1:,j]&good[:-1,j]
        if keep.any():
            last=R.from_quat(fixes[:-1,j,3:][keep])
            now=R.from_quat(fixes[1:,j,3:][keep])
            result[label+'_directly_observed_net_turns']=float((now*last.inv()).as_rotvec()[:,0].sum()/(2*np.pi))
            result[label+'_directly_observed_seconds']=float(keep.sum()*.08)
    np.savez_compressed(out/'camera_samples.npz',time_s=(idx+1)*.02,external=fixes[:,0],palm=fixes[:,1])
    (out/'camera_review.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':
    root=here.parents[2]
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('--assets',default=root/'simtoolreal/assets/gmh15')
    p.add_argument('--layout',default=root/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json')
    p.add_argument('--record',type=Path)
    args=p.parse_args()
    replay(args.path,args.assets,args.layout,args.record)
