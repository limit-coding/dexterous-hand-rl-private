"""Side-by-side camera replay of the same preselected, held-out physical trajectory."""
from pathlib import Path
import json
import subprocess
import sys
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont
from render import here,root,PalmCamera
from size_trial import prepare
sys.path.insert(0,str(root.parent/'hand_only'))
from external_review import external_frame

stem=here/'fusion_camearly35_A'
with np.load(str(stem)+'_camera.npz') as cam,np.load(str(stem)+'_hand.npz') as h:
    ticks=cam['ticks']
    pose=h['pose'][ticks-1,64]
    joints=cam['joints'][:,0]
    assert h['end'][64]<0 or h['end'][64]>500
base_layout=root.parents[2]/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json'
small,small_layout=prepare()
assets=root.parents[2]/'simtoolreal/assets/gmh15'
cams=[PalmCamera(assets,base_layout),small(assets,small_layout)]
cams[1].square*=2/3
external=PalmCamera(assets,base_layout)
external.external.lookat[:]=[.004,.132,.285]
external.external.distance,external.external.azimuth,external.external.elevation=.31,20,-37
paths=[here,here/'24毫米标签']
saved=[]
for f in paths:
    with np.load(f/'A_标签测量.npz') as z:saved.append(z['measured'][:,0])
summary=[{r['tick']:r for r in json.loads((p/'逐窗口_A.json').read_text())['rows'] if r['trial']==0} for p in paths]
tt='/Users/limit/Library/Fonts/NotoSansCJKsc-Regular.otf'
fonts={k:ImageFont.truetype(tt,k) for k in (16,19,22,27)}
out=here/'同一拨动两种标签.mp4'
temp=out.with_suffix('.tmp.mp4')
cmd=['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1080x424','-r','10','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','19','-movflags','+faststart',str(temp)]
encoder=subprocess.Popen(cmd,stdin=subprocess.PIPE)
try:
    for k,t in enumerate(ticks):
        frame=Image.new('RGB',(1080,424),'#f7f7f3')
        d=ImageDraw.Draw(frame)
        def label(x,y,txt,size=19,color='#24383a'):
            d.text((x,y),txt,font=fonts[size],fill=color)
        label(12,5,'同一次换指 · 54 mm 方块',27)
        label(950,9,f'{t/50:.1f} 秒',22)
        p=pose[k]
        ext=external_frame(external,joints[k],p)
        frame.paste(Image.fromarray(ext).resize((350,263)),(7,48))
        label(8,315,'外部视角',22)
        label(8,351,'动作来自编码器和五指触觉',16)
        if t>=210:label(8,379,f"最近两秒真实净转 {summary[0][t]['truth']:.1f}°",16)
        for j,cam in enumerate(cams):
            rgb=cam.rgb(joints[k],p[:3],p[3:])
            fix,found=cam.estimate(rgb)
            assert (fix is not None)==np.isfinite(saved[j][k,0])
            if fix is not None:np.testing.assert_allclose(fix,saved[j][k],atol=1.e-5)
            rgb=rgb.copy()
            for tag,poly in found:cv2.polylines(rgb,[poly.astype(np.int32)],True,(40,220,170),3)
            x=367+358*j
            frame.paste(Image.fromarray(rgb).resize((350,263)),(x,48))
            label(x,315,f'掌部相机 · 黑框 {36 if j==0 else 24} mm',22)
            label(x,351,'已读到标签位姿' if fix is not None else '暂未读到标签位姿',16,'#176952' if fix is not None else '#895b3f')
            if t>=210:label(x,379,f"标签与手感合计测得 {summary[j][t]['camera_plus_hand']:.1f}°",16)
        encoder.stdin.write(frame.tobytes())
        if t==310:frame.save(here/'同一拨动两种标签.jpg',quality=93)
finally:
    encoder.stdin.close()
    for obj in cams+[external]:obj.renderer.close()
assert encoder.wait()==0
temp.replace(out)
