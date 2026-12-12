"""Summarize fixed-target and active trials and render one representative matched pair."""
import argparse
import json
from pathlib import Path
import subprocess
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from replay import here, PalmCamera, external_frame


def review(path):
    spec = json.loads(path.read_text())
    with np.load(path.with_suffix('.npz')) as data:
        pose, joints, layout, drop, invalid = [data[key] for key in ('pose','joints','layout','first_drop','first_invalid')]
    n = pose.shape[1]
    rot = Rotation.from_quat(pose[:,:,3:].reshape(-1,4))
    x = (rot[n:]*rot[:-n].inv()).as_rotvec().reshape(len(pose)-1,n,3)[:,:,0]
    angle = np.vstack((np.zeros(n), np.rad2deg(x.cumsum(0))))
    dist = np.linalg.norm(pose[:,:,:3]-pose[0,:,:3],axis=-1)*1000
    rows = []
    for (radius, method), order in zip(spec['arms'],layout):
        samples = {}
        for tick in (5,20,50,150):
            kept = ((drop[order]<0)|(drop[order]>tick)) & ((invalid[order]<0)|(invalid[order]>tick))
            active = order[kept]
            samples[str(tick)] = dict(kept=int(kept.sum()), net_x_degrees=float(np.median(angle[tick,active])),
                                      moved_mm=float(np.median(dist[tick,active])))
        rows.append(dict(radius_mm=radius,method=method,samples=samples))
    # Choose the surviving pair closest in L1 distance to both 0.4 s group medians.
    pair = layout[2:]
    target = angle[20,pair]
    loss = np.abs(target - np.median(target,axis=1,keepdims=True)).sum(0)
    loss[((drop[pair]>=0)|(invalid[pair]>=0)).any(0)] = np.inf
    trial = int(loss.argmin())
    selected = pair[:,trial]
    base = here.parents[2]
    cam = PalmCamera(base/'simtoolreal/assets/gmh15',base/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json')
    cam.external.lookat[:] = [.004,.132,.285]
    cam.external.distance,cam.external.azimuth,cam.external.elevation = .31,20,-37
    output = path.parent/'固定抓姿与主动拨动.mp4'
    proc = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x412','-r','25','-i','-',
                             '-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],stdin=subprocess.PIPE)
    try:
        for tick in range(0,151,2):
            views = []
            for lane, label in zip(selected, ('Holding initial targets','Encoder + touch spinning')):
                rgb = cv2.resize(external_frame(cam,joints[tick,lane],pose[tick,lane]),(480,360))
                banner = np.full((52,480,3),24,np.uint8)
                cv2.putText(banner,label,(9,21),0,.62,(235,235,235),1,cv2.LINE_AA)
                cv2.putText(banner,f't {tick*.02:.2f} s     X {angle[tick,lane]:+.1f} deg     shift {dist[tick,lane]:.1f} mm',
                            (9,43),0,.5,(200,227,226),1,cv2.LINE_AA)
                views.append(np.vstack((rgb,banner)))
            proc.stdin.write(np.hstack(views).tobytes())
    finally:
        cam.renderer.close()
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError('ffmpeg failed')
    (path.parent/'static_summary5.json').write_text(json.dumps(dict(rows=rows,video_trial=trial),indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    review(p.parse_args().report)
