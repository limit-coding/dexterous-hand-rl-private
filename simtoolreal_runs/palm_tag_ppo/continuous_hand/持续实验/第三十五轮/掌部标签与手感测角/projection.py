"""Diagnose clipping using geometric projections only after the pixel-only measurements are frozen."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from render import PalmCamera,root,here

def run():
    layout=root.parents[2]/'gmh15_cube_kit/yellow_black/yellow_tags_54mm.json'
    faces=json.loads(layout.read_text())['faces']
    cam=PalmCamera(root.parents[2]/'simtoolreal/assets/gmh15',layout)
    k,cam_pos,cam_rot=cam.K.copy(),cam.cam_pos.copy(),cam.cam_rot.copy()
    cam.renderer.close()
    out={}
    for size,folder in [(36,here),(24,here/'24毫米标签')]:
        if not all((folder/(lab+'_标签测量.npz')).exists() for lab in 'AB'):continue
        total=np.zeros((2,2),dtype=int)
        per_seed=[]
        for lab in 'AB':
            with np.load(here/f'fusion_camearly35_{lab}_hand.npz') as hand,np.load(folder/(lab+'_标签测量.npz')) as measured:
                mask=measured['alive'];fix=np.isfinite(measured['measured'][:,:,0])[mask]
                state=hand['pose'][measured['ticks']-1,64:][mask]
            rot=Rotation.from_quat(state[:,3:]).as_matrix()
            inside=np.zeros(len(fix),dtype=bool)
            for f in faces:
                center=np.array(f['center'])*.001
                corners=np.array(f['TL_TR_BR_BL'])*.001
                local=center+(corners-center)*(size/36)
                world=local@rot.transpose(0,2,1)+state[:,:3][:,None,:]
                fc=state[:,:3]+(rot@center)
                normal=rot@np.cross(f['right'],f['up'])
                front=((cam_pos-fc)*normal).sum(1)>0
                cc=(world-cam_pos)@cam_rot
                positive=(cc[:,:,2]>.0001).all(1)
                uv=cc@k.T
                uv=uv[:,:,:2]/np.where(abs(uv[:,:,2:])<1.e-12,np.nan,uv[:,:,2:])
                within=(uv[:,:,0]>=0)&(uv[:,:,0]<=639)&(uv[:,:,1]>=0)&(uv[:,:,1]<=479)
                inside|=front&positive&within.all(1)
            counts=np.bincount(2*inside.astype(int)+fix.astype(int),minlength=4).reshape(2,2)
            total+=counts
            per_seed.append(counts.tolist())
        out[str(size)]=dict(table_rows_inframe_no_yes_cols_fix_no_yes=total.tolist(),by_seed=per_seed,
            share_misses_lacking_full_marker=float(total[0,0]/total[:,0].sum()))
    (here/'标签投影与漏检.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print(out)
if __name__=='__main__':run()
