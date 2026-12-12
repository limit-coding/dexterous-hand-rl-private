from pathlib import Path
import subprocess
from PIL import Image,ImageDraw,ImageFont
import numpy as np
here=Path(__file__).resolve().parent
run=here/'pilot'
z=np.load(run/'trace.npz')
frames=sorted((run/'frames').glob('*.jpg'))
fonts={n:ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf',n) for n in (17,19,24)}
out=here/'GMH15_相机视野往返对照.mp4'
titles=['原摆位  ±30°','原摆位  ±15°','预倾 12°  ±15°','预倾 12°  加回退动作']
cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1200x600','-r','12.5','-i','-','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
r=z['samples']
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
    for frame in frames:
        t=int(frame.stem)
        im=Image.new('RGB',(1200,600),'#172831');d=ImageDraw.Draw(im)
        d.text((12,5),f'GMH15    同一起点的摆位与指令对照    {t*.02:.2f} 秒',font=fonts[24],fill='white')
        im.paste(Image.open(frame),(0,73))
        for group,title in enumerate(titles):
            j=group*4;x=300*group
            d.text((x+9,43),title,font=fonts[19],fill='#fbd58f')
            rr=r[(r[:,0]==t)&(r[:,1]==j)]
            fix=len(rr)>0 and rr[0,2]==1
            live=z['active'][t,j]
            target=((30 if group==0 else 15)*np.array([1,0,-1,0]))[z['phase'][t,j]%4]
            d.text((x+8,535),f'指令 {target:+d}°   实际 {z["twists"][t,j]:+.1f}°' if live else '回合结束',font=fonts[17],fill='white')
            d.text((x+8,565),'本帧取得位姿' if fix else '本帧无新位姿',font=fonts[17],fill='#b5eacb' if fix else '#ffc18d')
        ff.stdin.write(im.tobytes())
    ff.stdin.close();assert ff.wait()==0
