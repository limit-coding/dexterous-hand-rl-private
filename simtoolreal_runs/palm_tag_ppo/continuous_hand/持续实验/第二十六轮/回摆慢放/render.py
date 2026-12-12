"""Render a fixed three-second excerpt from the median-turn successful validation trial."""
import json,subprocess,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial.transform import Rotation
from matplotlib import font_manager
folder=Path(__file__).resolve().parent
root=folder.parents[2]
sys.path.insert(0,str(root.parent/'hand_only'))
sys.path.insert(0,str(folder.parent/'回摆时段'))
from external_review import PalmCamera,external_frame
from phase_bins import clock

report_dir=folder.parent.parent/'第二十三轮'
r=json.loads((report_dir/'fusion_rate23_B.json').read_text())
note=json.loads((report_dir/'fusion_rate23_B_video.json').read_text())
row=next(i for i in r['rows'] if i['condition']==note['condition'])
good=np.flatnonzero(row['passed'])
turns=np.asarray(row['turns'])[good]
j=good[np.argmin(np.abs(turns-np.median(turns)))]
assert j==note['original_trial'] and note['condition']=='pad5_rate110'
with np.load(folder/'fusion_rate23_B_video.npz') as z:
    pose,joints=z['pose'][:,0],z['joints'][:,0]
q=Rotation.from_quat(np.vstack(([0.,0.,0.,1.],pose[:,3:])))
cum=np.r_[0.,np.rad2deg((q[1:]*q[:-1].inv()).as_rotvec()[:,0]).cumsum()]
np.testing.assert_allclose(cum[-1]/360,row['turns'][j],atol=.002)
ph=clock(r,1.1,json.loads((root/'run/rhythm_a7.json').read_text())[0]['params'])
cam=PalmCamera(root.parents[2]/'simtoolreal/assets/gmh15',root.parents[2]/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json')
cam.external.lookat[:]=[.004,.132,.285]
cam.external.distance,cam.external.azimuth,cam.external.elevation=.31,20,-37
font=font_manager.findfont('PingFang SC')
def f(s):return ImageFont.truetype(font,size=s)
small,normal,big=f(17),f(21),f(26)
out=folder/'加速后拨动周期慢放.mp4'
p=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1000x480','-r','25','-i','-','-an','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
ticks=np.arange(751,901)
angles=[]
for tick in ticks:
    rgb=external_frame(cam,joints[tick-1],pose[tick-1])
    image=Image.new('RGB',(1000,480),'#f6f7f4')
    image.paste(Image.fromarray(rgb),(0,0))
    d=ImageDraw.Draw(image)
    d.text((658,24),'固定轴连续拨动',font=big,fill='#23332f')
    d.text((658,72),'54 mm 方块 · 后段加速 10%',font=small,fill='#40504b')
    d.text((658,100),f'仿真 {tick/50:.2f} 秒   |   半速回放',font=small,fill='#40504b')
    angle=float(cum[tick]-cum[tick-5])
    k=int((ph[tick-3]%1)*8)
    d.text((658,164),'最近 100 ms 的净转角',font=normal,fill='#23332f')
    d.text((658,205),f'{angle:+.1f}°',font=big,fill='#a65032' if angle<0 else '#187568')
    d.text((658,282),'这段动作中点的指令相位',font=normal,fill='#23332f')
    for n in range(8):
        x=660+39*n
        color=('#ae6740' if n==0 else '#247569') if k==n else '#d8ded8'
        d.rounded_rectangle((x,327,x+32,362),4,fill=color)
        d.text((x+11,331),str(n+1),font=small,fill='white' if k==n else '#4b5951')
    d.text((658,396),'正值为沿目标方向拨动',font=small,fill='#435349')
    d.text((658,425),'负值为方块向反方向回摆',font=small,fill='#435349')
    p.stdin.write(image.tobytes())
    angles.append(angle)
p.stdin.close()
assert p.wait()==0
cam.renderer.close()
(folder/'慢放记录.json').write_text(json.dumps(dict(seed=r['seed'],trial=int(j),successful_n=len(good),frames=len(ticks),
        first_frame_tick=int(ticks[0]),last_frame_tick=int(ticks[-1]),rpm_source_turns=row['turns'][j],
        min_100ms_deg=min(angles),max_100ms_deg=max(angles)),indent=2))
