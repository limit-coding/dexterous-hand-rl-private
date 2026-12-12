"""Certify cube clearance using supporting planes of the two fixed meshes in world coordinates."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def build():
    folder=Path(__file__).resolve().parent
    scene=ET.parse(folder.parent/'camera_scene.xml').getroot()
    scene.find('compiler').set('meshdir',str(folder.parents[2]/'simtoolreal/assets/gmh15'))
    m=mj.MjModel.from_xml_string(ET.tostring(scene,encoding='unicode'))
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    cube=int(m.body('cube').geomadr[0])
    np.testing.assert_allclose(m.geom_pos[cube],0,atol=1.e-9)
    np.testing.assert_allclose(m.geom_quat[cube],[1,0,0,0],atol=1.e-9)
    grid=np.arange(64)
    z=1-2*(grid+.5)/len(grid)
    phi=grid*np.pi*(3-np.sqrt(5))
    direction=np.column_stack((np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z))
    direction=np.vstack((direction,np.eye(3),-np.eye(3)))
    parts=[]
    for name in ('right_palm_link','right_index_camera_link_0'):
        mesh=m.mesh(name).id
        geom,=np.flatnonzero((m.geom_type==mj.mjtGeom.mjGEOM_MESH)&(m.geom_dataid==mesh))
        first=m.mesh_vertadr[mesh]
        vertices=m.mesh_vert[first:first+m.mesh_vertnum[mesh]] @ d.geom_xmat[geom].reshape(3,3).T + d.geom_xpos[geom]
        normals=ConvexHull(vertices).equations[:,:3]
        indices=np.unique((normals@direction.T).argmax(0))
        # Include arbitrary separating normals between mesh-face normals. Face-only
        # tests can miss a hand edge opposite a cube face while the cube turns.
        az,el=np.meshgrid(np.deg2rad(np.arange(30,151,10)),np.deg2rad(np.arange(-10,81,10)))
        front=np.stack((np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)),axis=-1).reshape(-1,3)
        chosen=np.concatenate((normals[indices],front),axis=0)
        np.testing.assert_allclose(np.linalg.norm(chosen,axis=1),1.,atol=1.e-8)
        parts.append(dict(name=name,normals=chosen.tolist(),support=(vertices@chosen.T).max(0).tolist()))
    return dict(half_size_m=m.geom_size[cube].tolist(),parts=parts)


def audit(planes,path):
    source=json.loads(path.with_name(path.stem+'_clearance.json').read_text())
    with np.load(path) as f:
        poses=f['pose']
        np.testing.assert_array_equal(f['trials'],source['trials'])
        np.testing.assert_array_equal(f['arms'],source['arms'])
    results=[]
    for trial in poses.transpose(1,0,2):
        matrix=Rotation.from_quat(trial[:,3:]).as_matrix()
        gaps=[]
        for part in planes['parts']:
            normals=np.array(part['normals'])
            cube_radii=np.abs(np.einsum('ni,tij->tnj',normals,matrix))@planes['half_size_m']
            # The furthest vertex of the whole fixed hull lies at or behind support.
            # Positive gap along any unit normal guarantees at least that gap in 3D.
            sep=trial[:,:3] @ normals.T - part['support'] - cube_radii
            gaps.append(sep.max(axis=1))
        results.append(1000*np.min(gaps))
    exact=np.asarray(source['minimum_mm'])
    result=np.asarray(results)
    certificate=result>1.01
    eligible=exact>1.
    assert not np.any(certificate & ~eligible)
    return dict(seed=source['seed'],successes=len(result),exact_1mm=int(eligible.sum()),
                certified_1mm=int(certificate.sum()),false_positive=int((certificate&~eligible).sum()),
                conservative_minimum_mm=results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('poses',type=Path,nargs='+')
    a=p.parse_args()
    planes=build()
    a.out.write_text(json.dumps(planes,indent=2,allow_nan=False))
    for path in a.poses:
        row=audit(planes,path)
        path.with_name(path.stem+'_planes.json').write_text(json.dumps(row,indent=2,allow_nan=False))
        print({k:v for k,v in row.items() if k!='conservative_minimum_mm'})
