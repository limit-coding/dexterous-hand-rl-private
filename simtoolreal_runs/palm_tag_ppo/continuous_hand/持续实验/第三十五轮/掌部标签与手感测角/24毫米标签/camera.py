"""Live renderer and image-only PnP estimator, using cube coordinates in metres."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

class PalmCamera:
    def __init__(self, assets, layout_path):
        scene=ET.parse(Path(__file__).with_name('camera_scene.xml'))
        scene.getroot().find('compiler').set('meshdir',str(assets))
        self.model=mujoco.MjModel.from_xml_string(ET.tostring(scene.getroot(),encoding='unicode'))
        self.data=mujoco.MjData(self.model)
        self.renderer=mujoco.Renderer(self.model,height=480,width=640)
        self.joints=[self.model.joint(f'right_{finger}_joint_{j}').qposadr[0]
                     for finger in ('thumb','index','middle','ring','pinky') for j in range(3)]
        self.cube=self.model.jnt_qposadr[self.model.body('cube').jntadr[0]]
        mujoco.mj_forward(self.model,self.data)
        ci=self.model.camera('palm_camera').id
        self.cam_pos=self.data.cam_xpos[ci].copy()
        self.cam_rot=self.data.cam_xmat[ci].reshape(3,3) @ np.diag([1.,-1.,-1.])
        self.external=mujoco.MjvCamera()
        self.external.distance,self.external.azimuth,self.external.elevation=.27,20,-35
        self.external.lookat[:]=[.0038,.105,.283]
        ar=cv2.aruco
        params=ar.DetectorParameters()
        params.cornerRefinementMethod=ar.CORNER_REFINE_SUBPIX
        self.detector=ar.ArucoDetector(ar.getPredefinedDictionary(ar.DICT_APRILTAG_36h11),params)
        self.faces={f['id']:f for f in json.loads(Path(layout_path).read_text())['faces']}
        f=240/np.tan(np.deg2rad(75/2))
        self.K=np.array([[f,0,319.5],[0,f,239.5],[0,0,1.]])
        self.square=.018*np.array([[-1,1,0],[1,1,0],[1,-1,0],[-1,-1,0]],float)

    def rgb(self,joints,xyz,xyzw):
        self.data.qpos[self.joints]=joints
        self.data.qpos[self.cube:self.cube+7]=np.r_[xyz,xyzw[[3,0,1,2]]]
        mujoco.mj_forward(self.model,self.data)
        self.renderer.update_scene(self.data,camera='palm_camera')
        return self.renderer.render()

    def estimate(self,image):
        corners,ids,_=self.detector.detectMarkers(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY))
        found=[] if ids is None else [(int(i),c.reshape(4,2)) for i,c in zip(ids.flatten(),corners) if int(i) in self.faces]
        if not found:
            return None,found
        xyz=np.vstack([self.faces[i]['TL_TR_BR_BL'] for i,_ in found]).astype(np.float64)*.001
        pixels=np.vstack([c for _,c in found]).astype(np.float64)
        if len(found)==1:
            face=self.faces[found[0][0]]
            right,up=np.array(face['right']),np.array(face['up'])
            marker=np.column_stack([right,up,np.cross(right,up)])
            ok,rv,tr=cv2.solvePnP(self.square,pixels,self.K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok: return None,found
            r=cv2.Rodrigues(rv)[0] @ marker.T
            p=tr.ravel()-r@(np.array(face['center'])*.001)
        else:
            ok,rv,tr=cv2.solvePnP(xyz,pixels,self.K,None,flags=cv2.SOLVEPNP_SQPNP)
            if not ok: return None,found
            r,p=cv2.Rodrigues(rv)[0],tr.ravel()
        points=xyz@r.T+p
        if not np.isfinite(points).all() or points[:,2].min()<=0: return None,found
        uv=points@self.K.T
        if np.sqrt(np.mean(np.sum((uv[:,:2]/uv[:,2:]-pixels)**2,axis=1)))>3: return None,found
        pos=self.cam_pos+self.cam_rot@p
        quat=Rotation.from_matrix(self.cam_rot@r).as_quat()
        return np.r_[pos,quat],found
