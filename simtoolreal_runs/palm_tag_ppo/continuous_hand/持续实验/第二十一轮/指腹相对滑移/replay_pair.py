import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
folder=Path(__file__).resolve().parents[1]
root=folder.parents[1]
sys.path.insert(0,str(root.parent/'hand_only'))
from external_review import external_frame, PalmCamera


def render(base):
    with np.load(base.with_name(base.stem+'_contacts.npz')) as z:
        seed=int(z['seed'])
        names=z['arms'].tolist()
        groups=[names.index(key) for key in ('pad8_tuned','pad1_tuned')]
        pose,joints,touch,drop=[z[key][:,groups] for key in ('pose','joints','held_force','drop')]
    end=np.where(drop.any(0),drop.argmax(0)+1,-1)
    candidates=np.flatnonzero((end[0]<0)&(end[1]>0))
    out=folder/'指腹摩擦配对录像'
    out.mkdir(exist_ok=True)
    meta=dict(seed=seed,n=end.shape[1],high_held_low_dropped=len(candidates),
              high_dropped_low_held=int(((end[0]>0)&(end[1]<0)).sum()))
    if len(candidates):
        trial=int(candidates[np.abs(end[1,candidates]-np.median(end[1,candidates])).argmin()])
        meta.update(trial=trial,low_drop_seconds=float(end[1,trial])*.02)
        cam=PalmCamera(root.parents[2]/'simtoolreal/assets/gmh15',
                       root.parents[2]/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json')
        cam.external.lookat[:]=[.004,.132,.285]
        cam.external.distance,cam.external.azimuth,cam.external.elevation=.34,20,-37
        font=ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',19)
        video=out/'两种指腹摩擦下的第一次拨动.mp4'
        proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x438',
                               '-r','25','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',
                               str(video)],stdin=subprocess.PIPE)
        try:
            for tick in range(2,211,2):
                sheet=Image.new('RGB',(960,438),(20,25,30)); draw=ImageDraw.Draw(sheet)
                for arm,mu in enumerate((.8,.1)):
                    dropped=end[arm,trial]
                    t=min(tick,dropped) if dropped>0 else tick
                    image=Image.fromarray(external_frame(cam,joints[t-1,arm,trial],pose[t-1,arm,trial]))
                    sheet.paste(image.resize((480,360)),(480*arm,36))
                    draw.text((480*arm+12,4),f'指腹摩擦 {mu:.1f}    指尖硬壳 0.8    掌面 0.1',font=font, fill='white')
                    active=int((touch[t-1,arm,trial]>.05).sum())
                    note=f'{t*.02:.2f} 秒    触觉读数超过 0.05 N 的手指有 {active} 根'
                    if dropped>0 and tick>=dropped:
                        note=f'{t*.02:.2f} 秒达到掉落判据，画面定格'
                    draw.text((480*arm+12,402),note,font=font,fill='white')
                proc.stdin.write(sheet.tobytes())
        finally:
            proc.stdin.close()
            code=proc.wait()
            cam.renderer.close()
        if code:
            raise subprocess.CalledProcessError(code,'ffmpeg')
        subprocess.run(['ffmpeg','-v','error','-i',str(video),'-f','null','-'],check=True)
    (out/'选样记录.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    render(Path(sys.argv[1]))
