"""Fit a cube-angle dependent finger cycle to rolling examples from the earlier policy."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser()
p.add_argument('data',type=Path)
p.add_argument('output',type=Path)
args=p.parse_args()
data=np.load(args.data)
q=data['qpos'][:,::3];target=data['target'][:,::3]; valid=data['valid'][:,::3]
rot=Rotation.from_quat(q[..., [19,20,21,18]].reshape(-1,4))
t,n=q.shape[:2]
mat=rot.as_matrix().reshape(t,n,3,3)
angle=np.angle(np.sum((mat[...,1,:]+1j*mat[...,2,:])**4,axis=-1))
delta=(rot[n:]*rot[:-n].inv()).as_rotvec().reshape(t-1,n,3)[...,0]
forward=np.pad(delta.cumsum(axis=0),((1,0),(0,0)))
keep=(forward[100:]-forward[:-100]>np.pi*0.8) & valid[100:] & valid[:-100]
feature=np.stack([np.ones_like(angle),np.cos(angle),np.sin(angle),np.cos(2*angle),np.sin(2*angle)],axis=-1)
coefs=np.linalg.lstsq(feature[50:-50][keep],target[52:-48][keep],rcond=None)[0]
print('training samples',keep.sum(),'coefficients',coefs.round(3))
args.output.write_text(json.dumps(coefs.tolist()))
