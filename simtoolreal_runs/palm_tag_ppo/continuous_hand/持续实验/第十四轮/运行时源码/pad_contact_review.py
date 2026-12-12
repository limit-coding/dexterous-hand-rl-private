"""Compare recorded terminal-link forces with the separate tactile-pad and finger-shell meshes."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np

FINGERS=('thumb','index','middle','ring','pinky')


def geometry():
    base=Path(__file__).resolve().parent
    scene=ET.parse(base.parent/'camera_scene.xml').getroot()
    scene.find('compiler').set('meshdir',str(base.parents[2]/'simtoolreal/assets/gmh15'))
    m=mj.MjModel.from_xml_string(ET.tostring(scene,encoding='unicode'))
    d=mj.MjData(m)
    pads,shells=[],[]
    for finger in FINGERS:
        for suffix,ids in (('tactile_link_0',pads),('link_2',shells)):
            mesh=m.mesh(f'right_{finger}_{suffix}').id
            geom,=np.flatnonzero((m.geom_type==mj.mjtGeom.mjGEOM_MESH)&(m.geom_dataid==mesh))
            ids.append(int(geom))
    joints=[int(m.joint(f'right_{s}_joint_{i}').qposadr[0]) for s in FINGERS for i in range(3)]
    cube=m.body('cube')
    return m,d,pads,shells,joints,int(cube.geomadr[0]),int(m.jnt_qposadr[cube.jntadr[0]])


def review(path,geo):
    m,d,pads,shells,adr,cube,joint=geo
    meta=json.loads(path.with_suffix('.json').read_text())
    with np.load(path) as z:
        pose,joints,force=[z[k][:,0] for k in ('pose','joints','forces')]
    assert force.shape==(len(pose),5) and joints.shape==(len(pose),15)
    assert np.all(force>=0) and np.isfinite(force).all()
    gap=np.empty((len(pose),2,5))
    for i,p in enumerate(pose):
        d.qpos[adr]=joints[i]
        d.qpos[joint:joint+7]=p[[0,1,2,6,3,4,5]]
        mj.mj_kinematics(m,d)
        for j,geoms in enumerate((pads,shells)):
            for k,g in enumerate(geoms):
                gap[i,j,k]=mj.mj_geomDistance(m,d,g,cube,.25,None)*1000
    # Requiring the gap at the previous and next 20 ms sample reduces sensitivity
    # to the exact instant at which each physics engine reports contact.
    pad=np.minimum.reduce([gap[:-2,0,:],gap[1:-1,0,:],gap[2:,0,:]])
    shell=gap[1:-1,1,:]
    force=force[1:-1]
    out={}
    for limit in (.25,1.):
        rows=[]
        for idx in range(6):
            f=force if idx==5 else force[:,idx]
            g=pad if idx==5 else pad[:,idx]
            s=shell if idx==5 else shell[:,idx]
            active=f>limit
            far=active&(g>2)
            rows.append(dict(finger=FINGERS[idx] if idx<5 else 'all',active_samples=int(active.sum()),
                             far_2mm_three_frames=int(far.sum()),far_5mm_three_frames=int((active&(g>5)).sum()),
                             far_pad_near_shell=int((far&(s<=2)).sum()),
                             far_fraction=float(far.sum()/active.sum()) if active.any() else None,
                             far_force_fraction=float(f[far].sum()/f[active].sum()) if active.any() else None))
        out[str(limit)]=rows
    return dict(seed=meta['seed'],trial=meta['original_trial'],condition=meta['condition'],
                frames=len(pose),thresholds_N=out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('videos',type=Path,nargs='+')
    a=p.parse_args()
    geo=geometry()
    visits=[review(path,geo) for path in a.videos]
    a.out.write_text(json.dumps(visits,indent=2,allow_nan=False))
    for r in visits:
        print(r['condition'],r['frames'],[(k,v[-1]) for k,v in r['thresholds_N'].items()])
