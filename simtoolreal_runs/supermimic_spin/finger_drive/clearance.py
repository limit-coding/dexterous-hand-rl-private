"""Offline CAD clearance at recorded poses, using the palm and camera's convex collision meshes."""
from pathlib import Path
import argparse
import json
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

def scene_xml(meshes=None):
    meshes=meshes or Path(__file__).resolve().parents[3]/'simtoolreal/assets/gmh15'
    return f'''<mujoco><compiler angle="radian" meshdir="{meshes}"/><asset>
      <mesh name="p" file="right_palm_link.STL"/><mesh name="s" file="right_index_camera_link_0.STL"/></asset>
      <worldbody><body pos="0 0 .22" quat=".70710678 .70710678 0 0"><geom name="palm" type="mesh" mesh="p"/>
      <geom name="housing" type="mesh" mesh="s" pos="-.00451373698510787 .0201 -.03511" euler="-.833566385941898 0 0"/></body>
      <body><freejoint/><geom name="cube" type="box" size=".027 .027 .027"/></body></worldbody></mujoco>'''

def make_scene(meshes=None):
    m=mujoco.MjModel.from_xml_string(scene_xml(meshes))
    return m,mujoco.MjData(m)

def distances(poses,scene=None):
    model,data=scene or make_scene()
    out=np.empty((len(poses),2))
    for i,pose in enumerate(poses):
        data.qpos[:]=pose
        mujoco.mj_forward(model,data)
        for j,name in enumerate(('palm','housing')):
            out[i,j]=1000*mujoco.mj_geomDistance(model,data,model.geom(name).id,model.geom('cube').id,.2,None)
    return out.min(1)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('trace',type=Path)
    args=parser.parse_args()
    z=np.load(args.trace)
    raw=z['poses']
    if raw.shape[-1]==22:
        q=raw[:,15:]
    else:
        quat=Rotation.from_matrix(raw[:,18:].reshape(-1,3,3)).as_quat()
        q=np.c_[raw[:,15:18],quat[:,[3,0,1,2]]]
    gap=distances(q)
    print(json.dumps(dict(frames=len(gap),min_mm=float(gap.min()),median_mm=float(np.median(gap)),
                          share_below_1mm=float((gap<1).mean()),share_over_2mm=float((gap>2).mean())),indent=2))
