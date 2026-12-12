"""Render the fixed cohort-median uninterrupted three-minute trajectory at real time."""
from pathlib import Path
import hashlib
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
sys.path[:0]=[str(root),str(root.parent/'hand_only')]
from palm_mesh_review import fixed_geometry
from external_review import external_frame,PalmCamera

old=folder.parents[1]/'第三十二轮'
report=json.loads((old/'fusion_longfric32_A.json').read_text())
g=json.loads((old/'fusion_longfric32_A_successful_poses_clearance.json').read_text())
note=json.loads((folder/'fusion_longfric32_A_video.json').read_text())
row=next(r for r in report['rows'] if r['condition']=='normal_only')
assert row['palm_mu']==row['cube_mu_at_palm']==0 and row['palm_support'] and row['cube_mu_at_fingers']==.8
cohort=sorted((t,j) for j,t in enumerate(row['turns']) if row['passed'][j])
target,trial=cohort[len(cohort)//2]
seed=report['seed']
assert len(cohort)==29 and (seed,trial)==(note['seed'],note['original_trial']) and note['condition']=='normal_only'
minimum=next(gap for a,j,gap in zip(g['arms'],g['trials'],g['minimum_mm']) if a=='normal_only' and j==trial)
arc=folder/'fusion_longfric32_A_video.npz'
with np.load(arc) as z:
    pos,joint,forces=(z[k][:,0] for k in ['pose','joints','forces'])
assert pos.shape==(9000,7) and joint.shape==(9000,15) and forces.shape==(9000,5)
assert np.all((forces>=0)&(forces<=20.001))
rot=Rotation.from_quat(np.vstack(([0,0,0,1],pos[:,3:])))
cum=np.r_[0.,np.cumsum((rot[1:]*rot[:-1].inv()).as_rotvec()[:,0]/(2*np.pi))]
np.testing.assert_allclose(cum[-1],target,atol=.002)
model,data,geoms,cube,qa=fixed_geometry()
gap=np.empty(9000)
for i,p in enumerate(pos):
    data.qpos[qa:qa+7]=p[[0,1,2,6,3,4,5]]
    mj.mj_kinematics(model,data)
    gap[i]=1000*min(mj.mj_geomDistance(model,data,g,cube,.25,None) for g in geoms)
np.testing.assert_allclose(gap.min(),minimum,atol=.0001)
cv2.setNumThreads(1)
cam=PalmCamera(root.parents[2]/'simtoolreal/assets/gmh15',root.parents[2]/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json')
cam.external.lookat[:]=[.004,.132,.285]
cam.external.distance,cam.external.azimuth,cam.external.elevation=.31,20,-37
K=cam.K.copy()
ci=cam.model.camera('palm_camera').id
fontfile='/Users/limit/Library/Fonts/NotoSansCJKsc-Regular.otf'
fonts={k:ImageFont.truetype(fontfile,k) for k in [15,17,20,23,27]}
out=folder/'掌面零摩擦连续拨动180秒.mp4'
tmp=folder/'rendering.mp4'
enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1000x604','-r','25/2','-i','-','-an','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
readable=[]
try:
    for t in range(3,9000,4):
        frame=Image.new('RGB',(1000,604),'#f7f7f4')
        d=ImageDraw.Draw(frame)
        def label(x,y,s,k=20,color='#1c302f'):
            d.text((x,y),s,font=fonts[k],fill=color)
        v=pos[t]
        ext=external_frame(cam,joint[t],v)
        palm=cam.rgb(joint[t],v[:3],v[3:])
        cam.K=K.copy()
        cam.cam_pos=cam.data.cam_xpos[ci].copy()
        cam.cam_rot=cam.data.cam_xmat[ci].reshape(3,3)@np.diag([1.,-1.,-1.])
        fix,_=cam.estimate(palm)
        readable.append(fix is not None)
        label(22,9,'GMH15 · 掌面零摩擦 · 54 mm 方块',27)
        seconds=(t+1)*.02
        label(783,12,f'{seconds:05.1f} / 180 秒',23)
        frame.paste(Image.fromarray(ext).resize((610,457)),(12,62))
        frame.paste(Image.fromarray(palm).resize((340,255)),(639,62))
        label(640,324,'掌部相机',20)
        label(756,328,'标签可估姿' if fix is not None else '暂未读到位姿',17,'#34765d' if fix is not None else '#896342')
        label(640,365,'策略收到的指腹受力',20)
        for j,name in enumerate(['拇指','食指','中指','无名指','小指']):
            y=406+j*30
            label(640,y-7,name,17)
            d.rectangle((709,y+4,865,y+10),fill='#dbe1db')
            d.rectangle((709,y+4,709+156*min(1,forces[t,j]/20),y+10),fill='#397c70')
            label(885,y-8,f'{forces[t,j]:.1f} N',17)
        label(24,527,f'净转  {cum[t+1]:.2f} 圈',23)
        label(279,527,f'掌体及相机壳间隙  {gap[t]:.2f} mm',20)
        label(24,562,'固定轴仿真。掌面保留托举，指面摩擦保持原设定。动作由编码器和五指触觉控制。',17,'#516060')
        if t==399:frame.save(folder/'第8秒.jpg',quality=90)
        enc.stdin.write(frame.tobytes())
finally:
    cam.renderer.close()
    enc.stdin.close()
assert enc.wait()==0
tmp.replace(out)
r=dict(seed=seed,trial=trial,policy='normal_only',all_starts=report['n'],strict_three_minutes=len(cohort),
       turns=float(cum[-1]),turns_each_minute=np.diff(cum[::3000]).tolist(),min_gap_mm=float(gap.min()),min_gap_after10s_mm=float(gap[500:].min()),near_seconds_first10=float(np.sum(gap[:500]<=1)/50),
       min_2s_deg=float(np.min(cum[100:]-cum[:-100])*360),valid_camera_frames=int(sum(readable)),frames=len(readable),fps=12.5,
       force_archive_sha256=hashlib.sha256(arc.read_bytes()).hexdigest())
(folder/'回放核验.json').write_text(json.dumps(r,indent=2,allow_nan=False))
print(r,flush=True)
