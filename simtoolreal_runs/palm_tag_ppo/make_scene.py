"""Build the optical scene from the GMH15 right-hand URDF and printable 54 mm tag layout."""
from pathlib import Path
import json
import tempfile
import xml.etree.ElementTree as ET
import cv2
import mujoco
import numpy as np

here = Path(__file__).resolve().parent
repo = here.parents[1]
assets = repo/'simtoolreal/assets/gmh15'
layout = json.loads((repo/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json').read_text())
with tempfile.TemporaryDirectory() as tmp:
    model = mujoco.MjModel.from_xml_path(str(assets/'gmh15.urdf'))
    xml = Path(tmp)/'hand.xml'
    mujoco.mj_saveLastXML(str(xml),model)
    root = ET.parse(xml).getroot()
root.find('compiler').set('meshdir','.')  # The renderer supplies the asset directory at runtime.
world = root.find('worldbody')
mount = ET.Element('body',pos='0 0 .22',quat='.707106781 .707106781 0 0')
for element in list(world):
    mount.append(element)
    world.remove(element)
world.append(mount)
frame = next(f for f in mount.iter('frame') if f.find("geom[@mesh='right_index_camera_link_0']") is not None)
ET.SubElement(frame,'camera',name='palm_camera',pos='0 .0002 0',xyaxes='1 0 0 0 0 1',fovy='75')
visual = ET.SubElement(root,'visual')
ET.SubElement(visual,'global',offwidth='640',offheight='480')
ET.SubElement(visual,'map',znear='.002')
ET.SubElement(world,'light',pos='.1 .1 .7',diffuse='.6 .6 .6',ambient='.3 .3 .3')
ET.SubElement(world,'geom',type='plane',size='1 1 .01',rgba='.22 .26 .28 1')
cube = ET.SubElement(world,'body',name='cube')
ET.SubElement(cube,'freejoint')
ET.SubElement(cube,'geom',type='box',size='.027 .027 .027',rgba='.965 .855 .353 1')
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
def numbers(v):
    return ' '.join(map(str,map(float,v)))
for face in layout['faces']:
    right,up = np.asarray(face['right']),np.asarray(face['up'])
    black = cv2.aruco.generateImageMarker(dictionary,face['id'],8)==0
    for row,col in zip(*np.where(black)):
        pos=.02705*np.cross(right,up)+(col-3.5)*.0045*right+(3.5-row)*.0045*up
        ET.SubElement(cube,'geom',type='box',pos=numbers(pos),xyaxes=numbers(np.r_[right,up]),
                      size='.002252 .002252 .000005',rgba='.015 .015 .015 1',contype='0',conaffinity='0')
ET.ElementTree(root).write(here/'camera_scene.xml',encoding='unicode')
