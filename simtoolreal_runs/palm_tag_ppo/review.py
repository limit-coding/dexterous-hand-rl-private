"""Report photometric measurements independently of the policy and render the paired view."""
from pathlib import Path
from itertools import groupby
import json
import subprocess
import sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont

root=Path(sys.argv[1])
data=np.load(root/'trace.npz')
report=json.loads((root/'result.json').read_text())
n=report['trials']
live=data['active'][:,n:2*n]
r=data['records']
records=r[r[:,1]<n]
errors=data['errors'][:,:n]
age=data['age'][:,:n]
tracked=(age>=0)&live
fresh=tracked & (age==0)
gaps=[]
for j in range(n):
    accepted=records[records[:,1]==j,3]
    gaps.append(max((len(list(items)) for hit,items in groupby(accepted) if not hit),default=0)/report['camera_hz'])
summary={
    'active_captures':len(records),'captures_with_known_tag':int(records[:,2].sum()),
    'accepted_captures':int(records[:,3].sum()),'fraction_accepted':float(records[:,3].mean()),
    'acquisition_s':(data['first'][:n]*.02).tolist(),'longest_missed_s_per_lane':gaps
}
for label,mask in [('at_detection',fresh),('all_live_control_ticks',tracked)]:
    summary[label]=dict(median_mm_deg=np.median(errors[mask],axis=0).tolist(),
                        p90_mm_deg=np.percentile(errors[mask],90,axis=0).tolist())
for row in report['rows']:
    if 'turns' in row: row['median_turns']=float(np.median(row['turns']))
report['vision']=summary
(root/'report.json').write_text(json.dumps(report,indent=2))
print(summary)
frames=sorted((root/'frames').glob('*.jpg'))
if not frames: sys.exit(0)
fonts={n:ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf',n) for n in (18,21,24)}
rev='reverse' in root.name
title='正反 30° 循环' if rev else '连续单向转动'
output=root/('掌部视觉_正反转.mp4' if rev else '掌部视觉_连续转动.mp4')
cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x598','-r','12.5','-i','-','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
net=np.cumsum(data['angles'][:,n])/(2*np.pi)
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
    for file in frames:
        t=int(file.stem)
        im=Image.new('RGB',(1280,598),'#182931')
        d=ImageDraw.Draw(im)
        d.text((14,8),'GMH15   '+title+'     外部观察',font=fonts[24],fill='white')
        d.text((650,8),'控制输入    掌部相机  /  AprilTag',font=fonts[24],fill='#abdcc5')
        im.paste(Image.open(file).convert('RGB'),(0,51))
        d.text((14,542),f'{t*.02:.2f} 秒     '+(f'目标 {int((30,0,-30,0)[data["vision_phase"][t,0]%4]):+d}°' if rev else f'已净转 {net[t-1] if t else 0:.2f} 圈'),font=fonts[21],fill='white')
        state='本帧测得位姿' if fresh[t,0] else f'沿用上次位姿    已过 {age[t,0]:.2f} 秒'
        d.text((650,542),state,font=fonts[21],fill='#c1e7cf' if fresh[t,0] else '#f6ca91')
        d.text((1000,545),f'姿态误差 {errors[t,0,1]:.1f}°',font=fonts[18],fill='#e0e7ec')
        ff.stdin.write(im.tobytes())
    ff.stdin.close()
    assert ff.wait()==0
