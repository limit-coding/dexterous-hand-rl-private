"""One-finger adjustment when the nominal motor command crosses a tag's sightlines."""
import copy
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

class Sightlines:
    def __init__(self,cam):
        self.cam=cam
        self.m=copy.copy(cam.model)
        self.data=mujoco.MjData(self.m)
        self.fingers=('index','middle','ring','pinky','thumb')
        self.finger_by_geom={}
        for j in range(self.m.ngeom):
            mesh=int(self.m.geom_dataid[j])
            name=self.m.mesh(mesh).name if self.m.geom_type[j]==mujoco.mjtGeom.mjGEOM_MESH else ''
            self.m.geom_group[j]=0
            if 'camera' in name:continue
            for k,f in enumerate(self.fingers):
                if name.startswith('right_'+f+'_'):
                    self.m.geom_group[j]=4
                    self.finger_by_geom[j]=k
        assert set(self.finger_by_geom.values())==set(range(5))
        self.mask=np.array([0,0,0,0,1,0],dtype=np.uint8)
        self.geom=np.zeros(1,np.int32)
        self.blocks=0;self.changes=0
    def face_rays(self,pose):
        rot=R.from_quat(pose[3:]).as_matrix()
        faces=[]
        for f in self.cam.faces.values():
            corners=np.asarray(f['TL_TR_BR_BL'])*.001@rot.T+pose[:3]
            middle=corners.mean(0)
            normal=rot@np.cross(f['right'],f['up'])
            if normal@(self.cam.cam_pos-middle)/np.linalg.norm(self.cam.cam_pos-middle)<.27:continue
            points=(corners-self.cam.cam_pos)@self.cam.cam_rot
            if points[:,2].min()<.005:continue
            uv=points@self.cam.K.T
            uv=uv[:,:2]/uv[:,2:]
            if min(uv[:,0].min(),639-uv[:,0].max(),uv[:,1].min(),479-uv[:,1].max())<8:continue
            v=np.vstack((corners,(corners+np.roll(corners,1,axis=0))/2,middle))-self.cam.cam_pos
            ds=np.linalg.norm(v,axis=1)
            faces.append((v/ds[:,None],ds))
        return faces
    def blocked(self,hand,faces):
        self.data.qpos[self.cam.joints]=hand
        mujoco.mj_kinematics(self.m,self.data)
        best=None
        for rays,dist in faces:
            hits=[]
            for v,d in zip(rays,dist):
                h=mujoco.mj_ray(self.m,self.data,self.cam.cam_pos,v,self.mask,1,-1,self.geom)
                if 0<=h<d-.0005:hits.append(self.finger_by_geom[int(self.geom[0])])
            if not hits:return []
            if best is None or len(hits)<len(best):best=hits
        return best
    def choose(self,pose,nominal,alternatives):
        faces=self.face_rays(pose)
        if not faces:return None
        before=self.blocked(nominal,faces)
        if not before:return None
        self.blocks+=1
        count=len(before);choice=None
        for finger in sorted(set(before)):
            for opt in range(2):
                after=self.blocked(alternatives[2*finger+opt],faces)
                if len(after)<count:
                    count=len(after); choice=(finger,opt)
                if count==0:break
            if count==0:break
        self.changes+=int(choice is not None)
        return choice
