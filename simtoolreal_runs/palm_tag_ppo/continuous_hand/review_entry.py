"""Render two matched starting offsets, one improving and one worsening in a 60 s trial."""
import argparse
import json
import subprocess
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from replay import PalmCamera, external_frame, here


def render(report_path):
    root = here.parents[2]
    report = json.loads(report_path.read_text())
    with np.load(report_path.with_name(report_path.stem + '_trace.npz')) as z:
        poses, layout, offsets, steps, joints = [z[k] for k in ('pose','layout','offsets','video_steps','joints')]
    n = poses.shape[1]
    q = np.concatenate((np.tile([0.,0.,0.,1.], (1,n,1)), poses[:,:,3:]))
    rot = Rotation.from_quat(q.reshape(-1,4))
    delta = (rot[n:] * rot[:-n].inv()).as_rotvec().reshape(len(poses),n,3)[:,:,0]
    cum = np.vstack((np.zeros(n), np.cumsum(np.rad2deg(delta), axis=0)))
    window = cum[100:] - cum[:-100]
    a, _, b = report['rows']
    passed = np.asarray([a['passed'], b['passed']])
    dropped = np.asarray(a['drops']) | b['drops']
    cam = PalmCamera(root/'simtoolreal/assets/gmh15', root/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json')
    cam.external.lookat[:] = [.004,.132,.285]
    cam.external.distance, cam.external.azimuth, cam.external.elevation = .31,20,-37
    movie = report_path.parent/'起手两组对照.mp4'
    proc = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x440','-r','12.5','-i','-',
                             '-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)], stdin=subprocess.PIPE)
    cases = []
    try:
        for result in (True, False):
            # First switched, non-drop, discordant trial with a failing window visible in the clip.
            failed_group = 0 if result else 2
            weak_early = window[:200,layout[failed_group]].min(0) < 15
            eligible = (passed[1] == result) & (passed[0] != passed[1]) & ~dropped & report['switched'] & weak_early
            trial = int(np.flatnonzero(eligible)[0])
            order = layout[[0,2],trial]
            cases.append(dict(trial=trial, offset_mm=(offsets[trial]*1000).tolist(), speeds_min2=[a['min2'][trial], b['min2'][trial]]))
            for frame,t in enumerate(steps[steps < 300]):
                views = []
                for branch,(lane,label) in enumerate(zip(order,('Original fusion','Force-based phase switch'))):
                    rgb = cv2.resize(external_frame(cam,joints[frame,lane],poses[t,lane]),(480,360))
                    view = np.zeros((410,480,3),np.uint8)
                    view[:360] = rgb
                    status = 'PASS' if passed[branch,trial] else 'FAIL'
                    cv2.putText(view,f'{label}  |  60s: {status}',(8,380),0,.59,(240,240,240),1,cv2.LINE_AA)
                    window_text = f'{window[t-99,lane]:+.0f} deg' if t>=99 else 'collecting'
                    cv2.putText(view,f'Net X {cum[t+1,lane]:+.0f} deg  |  last 2s: {window_text}',(8,402),0,.52,(203,224,229),1,cv2.LINE_AA)
                    views.append(view)
                banner = np.full((30,960,3),28,np.uint8)
                cv2.putText(banner,f'GMH15   |   trial {trial}    same starting offset    |    simulation t = {(t+1)*.02:.2f} s',
                            (12,21),0,.57,(235,235,235),1,cv2.LINE_AA)
                proc.stdin.write(np.vstack((banner,np.hstack(views))).tobytes())
    finally:
        cam.renderer.close()
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError('ffmpeg failed')
    print(json.dumps(cases))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('report', type=Path)
    render(parser.parse_args().report)
