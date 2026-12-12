"""Show paired observed trajectories, freezing each lane at its first drop."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

folder=Path(__file__).resolve().parent
root=folder.parents[1]
sys.path.insert(0,str(root.parent/'hand_only'))
from external_review import external_frame, PalmCamera

def replay(stem):
    with np.load(folder/(stem+'_startup.npz')) as z:
        pos,joints,force,target,drop=[z[k] for k in ['pose','joints','feedback_N','target','drop']]
        seed=int(z['seed'])
        layout=z['layout']
    with np.load(folder/(stem+'_initial.npz')) as z:
        initial=z['pose']
        np.testing.assert_array_equal(z['layout'],layout)
        np.testing.assert_array_equal(z['offset_xyz_mm'],[[0,0,0],[-.6,6.6,5.1]])
        center=np.mean(initial[0,:,:3]-z['jitter_m'],axis=0)
    escaped=(np.linalg.norm(pos[:,:,:,:3]-center,axis=-1)>.11)|(pos[:,:,:,2]<.18)
    first=lambda flag:np.where(flag.any(0),flag.argmax(0)+1,-1)
    ticks=first(drop)
    np.testing.assert_array_equal(ticks,first(escaped))
    np.testing.assert_allclose(target[:30],np.broadcast_to(target[:1],target[:30].shape),rtol=0,atol=.0003)
    chosen=np.flatnonzero((ticks[0]<0)&(ticks[1]>0))
    if not len(chosen):
        raise ValueError('No example fits the stated selection rule')
    trial=int(chosen[np.abs(ticks[1,chosen]-np.median(ticks[1,chosen])).argmin()])
    notes=dict(seed=seed,n=int(layout.shape[1]),trial=trial,paired_nominal_held_candidate_dropped=len(chosen),
               paired_nominal_dropped_candidate_held=int(((ticks[0]>0)&(ticks[1]<0)).sum()),
               both_held=int((ticks<0).all(0).sum()),both_dropped=int((ticks>0).all(0).sum()),
               first_drops=ticks[:,trial].tolist(),drop_counts=(ticks>0).sum(axis=1).tolist(),
               drops_during_hold=((ticks>0)&(ticks<=30)).sum(axis=1).tolist())
    out=folder/'相同扰动下的起手对比'
    out.mkdir(exist_ok=True)
    scene_root=root.parents[2]
    cam=PalmCamera(scene_root/'simtoolreal/assets/gmh15',scene_root/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json')
    cam.external.lookat[:]=[.004,.132,.285]
    cam.external.distance,cam.external.azimuth,cam.external.elevation=.34,20,-37
    font=ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',20)
    proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x438',
                           '-r','25','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p',
                           '-movflags','+faststart',str(out/'前4.2秒.mp4')],stdin=subprocess.PIPE)
    try:
        for tick in range(2,211,2):
            sheet=Image.new('RGB',(960,438),(20,25,30))
            draw=ImageDraw.Draw(sheet)
            for arm,title in enumerate(['原标称摆放','无初始重叠的摆放']):
                end=ticks[arm,trial]
                t=min(tick,end) if end>0 else tick
                frame=Image.fromarray(external_frame(cam,joints[t-1,arm,trial],pos[t-1,arm,trial])).resize((480,360))
                sheet.paste(frame,(arm*480,36))
                draw.text((arm*480+12,4),title,font=font,fill='white')
                stage='初始持握' if tick<=30 else '拨动'
                label=f'{tick*.02:.2f} 秒   {stage}   触觉 >0.05 N：{sum(force[t-1,arm,trial]>.05)} 指'
                if end>0 and tick>=end:
                    label=f'{end*.02:.2f} 秒达到掉落判据，画面定格'
                draw.text((arm*480+12,402),label,font=font,fill='white')
            proc.stdin.write(sheet.tobytes())
    finally:
        proc.stdin.close()
        code=proc.wait()
        cam.renderer.close()
    if code:
        raise RuntimeError('ffmpeg encoding failed')
    subprocess.run(['ffmpeg','-v','error','-i',str(out/'前4.2秒.mp4'),'-f','null','-'],check=True)
    (out/'选样与掉落.json').write_text(json.dumps(notes,indent=2))
    print(notes)

if __name__=='__main__':
    replay(sys.argv[1])
