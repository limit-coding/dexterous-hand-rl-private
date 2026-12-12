"""Show the frictionless rollout and matched normal-friction rotation from the same initial pose."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw, ImageFont
folder=Path(__file__).resolve().parent
root=folder.parents[2]
sys.path[:0]=[str(root),str(root.parent/'hand_only')]
from external_review import PalmCamera,external_frame

with np.load(folder/'fusion_friction31_example.npz') as z:
    pose,normal,joint,forces=(z[k] for k in ['pose','normal_pose','joints','forces'])
    trial=int(z['trial'])
    assert int(z['normal_drop'])<0
r=json.loads((folder.parent/'fusion_friction31_A.json').read_text())
names=['normal_only','dual_normal']
rows=[next(row for row in r['rows'] if row['condition']==n) for n in names]
def cumulative(p):
    rot=Rotation.from_quat(np.vstack(([0,0,0,1],p[:,3:])))
    return np.r_[0.,np.cumsum((rot[1:]*rot[:-1].inv()).as_rotvec()[:,0])/(2*np.pi)]
curves=[cumulative(p) for p in [pose,normal]]
for row,curve in zip(rows,curves):
    assert row['passed'][trial]
    np.testing.assert_allclose(curve[-1],row['turns'][trial],atol=.002)
cam=PalmCamera(root.parents[2]/'simtoolreal/assets/gmh15',root.parents[2]/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json')
cam.external.lookat[:]=[.004,.132,.285]
cam.external.distance,cam.external.azimuth,cam.external.elevation=.31,20,-37
fonts={k:ImageFont.truetype('/Users/limit/Library/Fonts/NotoSansCJKsc-Regular.otf',k) for k in [15,18,20,22,25]}
out=folder/'保留托举去掉掌面摩擦60秒.mp4'
tmp=folder/'rendering.mp4'
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1024x540','-r','25/2','-i','-','-an','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
ink='#193630'
colors=['#067b69','#ac622b']
try:
    for tick in range(4,3001,4):
        frame=Image.new('RGB',(1024,540),'#f7f7f3')
        d=ImageDraw.Draw(frame)
        def label(x,y,s,size=18,color=ink):
            d.text((x,y),s,font=fonts[size],fill=color)
        label(16,8,'54 mm 方块 · 手掌保留托举，掌面摩擦为零',25)
        label(857,10,f'{tick/50:04.1f} / 60 秒',22)
        t=tick-1
        frame.paste(Image.fromarray(external_frame(cam,joint[t],pose[t])).resize((580,435)),(12,58))
        label(607,61,'相同起点的累计净转圈数',20)
        x0,x1,y0,y1=638,987,235,108
        for val in [0,2,4,6]:
            y=y0-(y0-y1)*val/7.5
            d.line((x0,y,x1,y),fill='#d4dfd9')
            label(614,y-12,str(val),15)
        label(x0,y0+4,'0 秒',15)
        label(x1-35,y0+4,'60 秒',15)
        for curve,color in zip(curves,colors):
            ids=np.r_[np.arange(0,tick,8),tick]
            xy=list(zip(x0+(x1-x0)*ids/3000,y0-(y0-y1)*curve[ids]/7.5))
            d.line(xy,fill=color,width=3)
        label(608,271,f'掌面零摩擦  {curves[0][tick]:.2f} 圈',18,colors[0])
        label(819,271,f'正常摩擦  {curves[1][tick]:.2f} 圈',18,colors[1])
        label(607,317,'零摩擦回合 · 策略收到的指腹受力',18)
        for j, finger in enumerate(['拇指','食指','中指','无名指','小指']):
            y=359+28*j
            label(612,y-6,finger,15)
            d.rectangle((679,y+3,858,y+10), fill='#d9e1db')
            d.rectangle((679,y+3,679+179*min(1,forces[t,j]/20),y+10), fill=colors[0])
            label(885,y-7,f'{forces[t,j]:.1f} N',15)
        label(16,503,'仿真原速回放 · 手指摩擦保持原设定 · 编码器与五指触觉控制',18)
        if tick==400:frame.save(folder/'第8秒.jpg',quality=90)
        proc.stdin.write(frame.tobytes())
finally:
    cam.renderer.close()
    proc.stdin.close()
assert proc.wait()==0
tmp.replace(out)
