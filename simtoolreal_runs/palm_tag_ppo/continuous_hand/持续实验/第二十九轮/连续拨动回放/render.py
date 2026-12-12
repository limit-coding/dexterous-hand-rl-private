"""Show two uninterrupted successful runs and measure the passive palm camera from rendered pixels."""
from pathlib import Path
import json
import subprocess
import sys
import cv2
import mujoco as mj
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial.transform import Rotation

folder=Path(__file__).resolve().parent
root=folder.parents[2]
sys.path.insert(0,str(root))
sys.path.insert(0,str(root.parent/'hand_only'))
from palm_mesh_review import fixed_geometry
from external_review import external_frame,PalmCamera

stem='fusion_guardmaterial28_A'
test=folder.parents[1]/'第二十八轮'
r=json.loads((test/(stem+'.json')).read_text())
geo=json.loads((test/(stem+'_successful_poses_clearance.json')).read_text())
assert r['seed']==geo['seed']==497612
row=next(a for a in r['rows'] if a['condition']=='guard_scan')
arm=np.array(geo['arms'])=='guard_scan'
with np.load(folder/(stem+'_successful_replay.npz')) as z:
    assert int(z['seed'])==r['seed'] and (z['arms']=='guard_scan').all()
    ids=z['trials']
    np.testing.assert_array_equal(ids,np.array(geo['trials'])[arm])
    pose,joints=z['pose'],z['joints']
gaps=np.array(geo['minimum_mm'])[arm]
first=np.array(geo['first_near_tick'])[arm]
turns=np.array(row['turns'])[ids]
clear=np.flatnonzero(gaps>1)
left=clear[np.argmin(abs(turns[clear]-np.median(turns[clear])))]
close=np.flatnonzero((first>210)&(first<=400))
right=close[np.argmin(abs(turns[close]-turns[left]))]
lanes=[left,right]
p,q=pose[:,lanes],joints[:,lanes]
cum=[]
for i,col in enumerate(lanes):
    rotation=Rotation.from_quat(np.vstack([[0,0,0,1],p[:,i,3:]]))
    dx=(rotation[1:]*rotation[:-1].inv()).as_rotvec()[:,0]
    cum.append(np.cumsum(dx)/(2*np.pi))
    np.testing.assert_allclose(cum[-1][-1],turns[col],atol=.002)
model,data,geoms,cube,addr=fixed_geometry()
gap=np.empty((3000,2))
for idx,sample in enumerate(p):
    for j,v in enumerate(sample):
        data.qpos[addr:addr+7]=v[[0,1,2,6,3,4,5]]
        mj.mj_kinematics(model,data)
        gap[idx,j]=1000*min(mj.mj_geomDistance(model,data,g,cube,.25,None) for g in geoms)
np.testing.assert_allclose(gap.min(0),gaps[lanes],atol=1e-4)
cv2.setNumThreads(1)
cam=PalmCamera(root.parents[2]/'simtoolreal/assets/gmh15',root.parents[2]/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json')
cam.external.lookat[:]=[.004,.132,.285]
cam.external.distance,cam.external.azimuth,cam.external.elevation=.31,20,-37
K=cam.K.copy()
ci=cam.model.camera('palm_camera').id
fontpath='/System/Library/Fonts/STHeiti Medium.ttc'
big=ImageFont.truetype(fontpath,24)
normal=ImageFont.truetype(fontpath,18)
small=ImageFont.truetype(fontpath,15)
out=folder/'同策略连续拨动60秒_外部与掌部画面.mp4'
tmp=out.with_name('rendering.mp4')
encoder=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','992x576','-r','10','-i','-','-an','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
frames=np.arange(4,3000,5)
valid=np.zeros((len(frames),2),bool)
err=np.full((len(frames),2),np.nan)
try:
    for fi,t in enumerate(frames):
        sheet=Image.new('RGB',(992,576),'#f4f4ef')
        draw=ImageDraw.Draw(sheet)
        draw.text((15,5),'54 mm 方块 · 编码器与五指触觉拨动',font=big,fill='#172b28')
        draw.text((775,9),f'仿真时间  {(t+1)*.02:05.1f} / 60 秒',font=normal,fill='#263834')
        for j,(offset,title) in enumerate([(0,'全程距掌与相机壳超过 1 mm'),(496,'换指时曾进入 1 mm 内')]):
            draw.text((offset+15,44),title,font=normal,fill='#154f45' if j==0 else '#794222')
            ang,pose0=q[t,j],p[t,j]
            ext=external_frame(cam,ang,pose0)
            sheet.paste(Image.fromarray(ext).resize((360,270)),(offset+64,70))
            rgb=cam.rgb(ang,pose0[:3],pose0[3:])
            cam.K=K.copy()
            cam.cam_pos=cam.data.cam_xpos[ci].copy()
            cam.cam_rot=cam.data.cam_xmat[ci].reshape(3,3)@np.diag([1.,-1.,-1.])
            fix,tags=cam.estimate(rgb)
            valid[fi,j]=fix is not None
            if fix is not None:
                err[fi,j]=np.degrees((Rotation.from_quat(fix[3:]).inv()*Rotation.from_quat(pose0[3:])).magnitude())
            sheet.paste(Image.fromarray(rgb).resize((230,172)),(offset+15,352))
            draw.text((offset+260,353),'掌部相机',font=normal,fill='#1d322f')
            draw.text((offset+260,385),'标签可估姿' if fix is not None else '当前无有效标签位姿',font=small,fill='#176654' if fix is not None else '#775b48')
            draw.text((offset+260,426),f'轴向净转  {cum[j][t]:.2f} 圈',font=normal,fill='#223c37')
            draw.text((offset+260,458),f'当前间隙  {gap[t,j]:.1f} mm',font=normal,fill='#8b4326' if gap[t,j]<=1 else '#223c37')
            draw.text((offset+260,490),f'截至此时最小  {gap[:t+1,j].min():.1f} mm',font=small,fill='#495951')
        draw.line((495,45,495,528),fill='#b9c3bb')
        draw.text((15,539),'同一策略、同一指腹材料，两个独立起点。掌部图像仅供测量。',font=normal,fill='#44554c')
        encoder.stdin.write(sheet.tobytes())
finally:
    cam.renderer.close()
    encoder.stdin.close()
assert encoder.wait()==0
tmp.replace(out)
stats=[]
for j,col in enumerate(lanes):
    missing=np.flatnonzero(np.diff(np.r_[False,~valid[:,j],False].astype(int))).reshape(-1,2)
    stats.append(dict(trial=int(ids[col]),turns=float(turns[col]),minimum_mm=float(gaps[col]),first_near_tick=int(first[col]),
                      usable_fixes=int(valid[:,j].sum()),frames=len(frames),orientation_error_median_deg=float(np.nanmedian(err[:,j])) if valid[:,j].any() else None,
                      longest_no_fix_s=float(np.max(missing[:,1]-missing[:,0])*.1) if len(missing) else 0.))
(folder/'回放核验.json').write_text(json.dumps(dict(seed=r['seed'],condition=row['condition'],clear_cohort=len(clear),early_near_cohort=len(close),
        cohort_successes=len(ids),rows=stats),indent=2,allow_nan=False))
