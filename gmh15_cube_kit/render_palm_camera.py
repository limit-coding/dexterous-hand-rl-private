"""Replay a measured7 trajectory with a fixed, CAD-derived palm camera and the printable tag layout."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

kit = Path(__file__).resolve().parent
repo = kit.parent
parser = argparse.ArgumentParser()
parser.add_argument('--trace',type=Path,default=repo/'simtoolreal_runs/rotation_20261119/spinX/trajectory.npz')
parser.add_argument('--lane',type=int,default=95)
parser.add_argument('--fovy',type=float,default=75.0)
parser.add_argument('--output',type=Path,default=kit)
args = parser.parse_args()
args.output.mkdir(parents=True,exist_ok=True)
urdf = repo/'simtoolreal/assets/gmh15/gmh15.urdf'
with tempfile.TemporaryDirectory() as tmp:
    raw = mujoco.MjModel.from_xml_path(str(urdf))
    path = Path(tmp)/'hand.xml'
    mujoco.mj_saveLastXML(str(path),raw)
    doc = ET.parse(path)
root = doc.getroot()
root.find('compiler').set('meshdir',str(urdf.parent))
world = root.find('worldbody')
mount = ET.Element('body',name='mount',pos='0 0 .22',quat='.707106781 .707106781 0 0')
for element in list(world):
    mount.append(element)
    world.remove(element)
world.append(mount)
frame = next(f for f in mount.iter('frame') if f.find("geom[@mesh='right_index_camera_link_0']") is not None)
ET.SubElement(frame,'camera',name='palm_camera',pos='0 .0002 0',xyaxes='1 0 0 0 0 1',fovy=str(args.fovy))
visual = ET.SubElement(root,'visual')
ET.SubElement(visual,'global',offwidth='640',offheight='480')
ET.SubElement(visual,'map',znear='.002')
ET.SubElement(world,'light',pos='.1 .1 .7',diffuse='.6 .6 .6',ambient='.3 .3 .3')
ET.SubElement(world,'geom',type='plane',size='1 1 .01',rgba='.22 .26 .28 1')
cube = ET.SubElement(world,'body',name='cube')
ET.SubElement(cube,'freejoint')
ET.SubElement(cube,'geom',type='box',size='.027 .027 .027',rgba='.40 .43 .46 1')
def numbers(v):
    return ' '.join(str(float(x)) for x in v)
def patch(pos,axes,half,level):
    ET.SubElement(cube,'geom',type='box',pos=numbers(pos),xyaxes=numbers(axes),
                  size=f'{half} {half} .000005',rgba=f'{level} {level} {level} 1',contype='0',conaffinity='0')
faces=json.loads((kit/'cube_tags.json').read_text())['faces']
tag_corners={f['id']:np.array(f['TL_TR_BR_BL'],dtype=np.float64)/1000 for f in faces}
for face in faces:
    right,up=np.asarray(face['right']),np.asarray(face['up'])
    normal=np.cross(right,up)
    axes=np.r_[right,up]
    patch(.02702*normal,axes,.020,.94)
    for row,bits in enumerate(face['black_cells']):
        for col,black in enumerate(bits):
            if black:
                patch(.02705*normal+(col-3.5)*.004*right+(3.5-row)*.004*up,axes,.002002,.015)
model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
data=mujoco.MjData(model)
names=[f'right_{finger}_joint_{i}' for finger in ('thumb','index','middle','ring','pinky') for i in range(3)]
joint=[model.joint(n).qposadr[0] for n in names]
cube_addr=model.jnt_qposadr[model.body('cube').jntadr[0]]
detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))
external=mujoco.MjvCamera()
external.distance,external.azimuth,external.elevation=.32,20,-35
record=np.load(args.trace); qpos=record['qpos'][:,args.lane];external.lookat[:]=qpos[0,15:18]
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf',21)
records=[]
focal=240/np.tan(np.deg2rad(args.fovy/2))
K=np.array([[focal,0,319.5],[0,focal,239.5],[0,0,1.]])
cam_id=model.camera('palm_camera').id
cube_id=model.body('cube').id
ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x526','-r',str(.5/float(record['dt'])),'-i','-','-pix_fmt','yuv420p','-c:v','libx264','-crf','19','-movflags','+faststart',str(args.output/'palm_camera.mp4')],stdin=subprocess.PIPE)
with mujoco.Renderer(model,height=480,width=640) as renderer:
    for t in range(0,len(qpos),2):
        data.qpos[joint]=qpos[t,:15]
        data.qpos[cube_addr:cube_addr+7]=qpos[t,15:22]
        mujoco.mj_forward(model,data)
        renderer.update_scene(data,camera=external)
        outside=renderer.render().copy()
        renderer.update_scene(data,camera='palm_camera')
        inside=renderer.render().copy()
        corners,ids,_=detector.detectMarkers(cv2.cvtColor(inside,cv2.COLOR_RGB2GRAY))
        ids_list=[] if ids is None else [int(i) for i in ids.ravel()]
        if ids_list:
            cv2.aruco.drawDetectedMarkers(inside,corners,ids,(75,214,130))
        elapsed=(t+1)*float(record['dt'])
        record_frame={'t':round(elapsed,3),'ids':ids_list}
        if ids_list and all(i in tag_corners for i in ids_list):
            obj=np.concatenate([tag_corners[i] for i in ids_list])
            pixels=np.concatenate([c.reshape(4,2) for c in corners]).astype(np.float64)
            if len(ids_list)==1:
                face=next(f for f in faces if f['id']==ids_list[0])
                right,up=np.array(face['right']),np.array(face['up'])
                marker_to_cube=np.column_stack((right,up,np.cross(right,up)))
                square=.016*np.array([[-1,1,0],[1,1,0],[1,-1,0],[-1,-1,0]],dtype=np.float64)
                ok,rvec,tvec=cv2.solvePnP(square,pixels,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if ok:
                    estimated_rot=cv2.Rodrigues(rvec)[0]@marker_to_cube.T
                    estimated_pos=tvec.ravel()-estimated_rot@(np.array(face['center'])/1000)
            else:
                ok,rvec,tvec=cv2.solvePnP(obj,pixels,K,None,flags=cv2.SOLVEPNP_SQPNP)
                if ok:
                    estimated_rot=cv2.Rodrigues(rvec)[0]
                    estimated_pos=tvec.ravel()
            if ok:
                world_to_cv=np.diag([1.,-1.,-1.])@data.cam_xmat[cam_id].reshape(3,3).T
                expect_pos=world_to_cv@(data.xpos[cube_id]-data.cam_xpos[cam_id])
                expect_rot=world_to_cv@data.xmat[cube_id].reshape(3,3)
                rel=estimated_rot.T@expect_rot
                record_frame['position_error_mm']=round(float(np.linalg.norm(estimated_pos-expect_pos)*1000),3)
                record_frame['orientation_error_deg']=round(float(np.rad2deg(np.arccos(np.clip((np.trace(rel)-1)/2,-1,1)))),3)
        records.append(record_frame)
        im=Image.new('RGB',(1280,526),'#1a252c')
        im.paste(Image.fromarray(outside),(0,46)); im.paste(Image.fromarray(inside),(640,46))
        draw=ImageDraw.Draw(im)
        draw.text((14,8),f'外部视角   |   GMH15 仿真   {elapsed:.2f} s',font=font,fill='white')
        label=', '.join(map(str,ids_list)) if ids_list else '无'
        draw.text((654,8),f'掌内相机估计视角   |   已检出 ID  {label}',font=font,fill='white')
        if t==0:
            im.save(args.output/'palm_camera.jpg',quality=94)
        ff.stdin.write(im.tobytes())
ff.stdin.close()
if ff.wait():
    raise RuntimeError('video encoding failed')
report={'trajectory':str(args.trace),'lane':args.lane,'fovy_deg_assumed':args.fovy,'resolution':[640,480],
        'frames':len(records),'frames_with_tag':sum(bool(r['ids']) for r in records),'detections':records}
(args.output/'palm_visibility.json').write_text(json.dumps(report,indent=2)+'\n')
print('frames with tags',report['frames_with_tag'],'of',len(records))
