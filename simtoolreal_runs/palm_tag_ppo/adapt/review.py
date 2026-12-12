"""Summarize paired independent rollouts and show the same placement across conditions."""
from pathlib import Path
import json
import subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont

here=Path(__file__).resolve().parent
names=['heldout_hold','heldout_predict','heldout_adapt']
labels=['沿用上次标签位姿','增加帧间位姿预测','预测 + PPO 动作微调']
reports=[json.loads((here/n/'result.json').read_text()) for n in names]
offsets=[np.load(here/n/'offset.npy') for n in names]
assert all(np.array_equal(offsets[0],x) for x in offsets[1:])
assert len({(r['seed'],r['n'],r['seconds']) for r in reports})==1
traces=[np.load(here/n/'trace.npz') for n in names]
for r,z in zip(reports,traces):
    x=z['errors']
    valid=np.isfinite(x[:,:,0])
    fresh=valid & (x[:,:,2]==0)
    stale=valid & (x[:,:,2]>0)
    r['median_pose_on_fix']=np.median(x[fresh,:2],axis=0).tolist()
    r['median_pose_between_fixes']=np.median(x[stale,:2],axis=0).tolist()
    for label,mask in [('short_gap',stale & (x[:,:,2]<=.24)),('gap_over_second',valid & (x[:,:,2]>1))]:
        r[label]=dict(control_samples=int(mask.sum()),median_mm_deg=np.median(x[mask,:2],axis=0).tolist() if mask.any() else None)
    r['per_trial_angle_deg']=np.nanmedian(x[:,:,1],axis=0).tolist()
    r['median_turns']=float(np.median(r['turns']))
    r['longest_age_s']=float(np.nanmax(x[:,:,2]))
    r['turns_first10']=list(map(float,np.sum(z['angles'][:500,:],axis=0)/(2*np.pi)))
(here/'paired_results.json').write_text(json.dumps(reports,indent=2))
print(json.dumps(reports),flush=True)
font='/System/Library/Fonts/Supplemental/Arial Unicode.ttf'
f=[ImageFont.truetype(font,i) for i in (17,20,24)]
times=sorted(set.intersection(*[set(p.stem for p in (here/n/'frames').glob('*.jpg')) for n in names]))
if not times: raise RuntimeError('No paired footage')
video=here/'GMH15_掌部视觉微调对照.mp4'
cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1152x702','-r','12.5','-i','-','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(video)]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
    for stem in times:
        step=int(stem)
        im=Image.new('RGB',(1152,702),'#192a32')
        dr=ImageDraw.Draw(im)
        dr.text((12,5),f'GMH15  ·  掌部视觉闭环   同一起点    {step*.02:05.2f} 秒',font=f[2],fill='white')
        for j,name in enumerate(names):
            left=384*j
            frame=Image.open(here/name/'frames'/f'{stem}.jpg')
            dr.text((left+12,43),labels[j],font=f[1],fill='#ffdc94')
            for k,y in enumerate((76,364)):
                im.paste(frame.crop((640*k,0,640*(k+1),480)).resize((384,288)),(left,y))
            e=traces[j]['errors'][step,0]
            turns=traces[j]['angles'][:step,0].sum()/(2*np.pi)
            dr.text((left+7,657),f'净转 {turns:.2f} 圈   姿态误差 {e[1]:.1f}°',font=f[0],fill='white')
            dr.text((left+7,678),'标签已更新' if e[2]==0 else f'距上次标签 {e[2]:.2f} 秒',font=f[0],fill='#bcdfcf')
        ff.stdin.write(im.tobytes())
    ff.stdin.close(); assert ff.wait()==0
