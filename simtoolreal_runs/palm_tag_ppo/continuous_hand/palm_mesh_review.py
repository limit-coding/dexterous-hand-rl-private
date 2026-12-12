"""Measure signed separation of the cube from both fixed palm and camera collision meshes."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np


def fixed_geometry():
    folder=Path(__file__).resolve().parent
    scene=ET.parse(folder.parent/'camera_scene.xml').getroot()
    scene.find('compiler').set('meshdir',str(folder.parents[2]/'simtoolreal/assets/gmh15'))
    model=mj.MjModel.from_xml_string(ET.tostring(scene,encoding='unicode'))
    data=mj.MjData(model)
    mj.mj_forward(model,data)
    geoms=[]
    for name in ('right_palm_link','right_index_camera_link_0'):
        idx,=np.flatnonzero((model.geom_type==mj.mjtGeom.mjGEOM_MESH)&(model.geom_dataid==model.mesh(name).id))
        geoms.append(int(idx))
    cube_body=model.body('cube')
    cube=int(cube_body.geomadr[0])
    assert np.allclose(model.geom_size[cube],.027)
    adr=int(model.jnt_qposadr[cube_body.jntadr[0]])
    # Verify the geometry query can report penetration and positive gaps for both rigid parts.
    for geom in geoms:
        center=data.geom_xpos[geom].copy()
        for shift,sign in ((.015,-1),(.2,1)):
            data.qpos[adr:adr+7]=np.r_[center+[0,0,shift],1,0,0,0]
            mj.mj_kinematics(model,data)
            assert sign*mj.mj_geomDistance(model,data,geom,cube,.5,None)>0
    return model,data,geoms,cube,adr


def analyze(path):
    model,data,geoms,cube,adr=fixed_geometry()
    with np.load(path) as z:
        pose,arms,trials,seed=z['pose'],z['arms'],z['trials'],int(z['seed'])
    assert len(pose) in (3000,9000) and pose.shape==(len(pose),len(arms),7)
    gaps=np.empty((len(pose),len(arms),2),dtype=np.float32)
    for j in range(len(arms)):
        for t,p in enumerate(pose[:,j]):
            data.qpos[adr:adr+7]=p[[0,1,2,6,3,4,5]]
            mj.mj_kinematics(model,data)
            for k,geom in enumerate(geoms):
                gaps[t,j,k]=1000*mj.mj_geomDistance(model,data,geom,cube,.25,None)
    minimum=gaps.min(axis=(0,2))
    records=[]
    for arm in np.unique(arms):
        group=arms==arm
        g=gaps[:,group].min(2)
        records.append(dict(arm=str(arm),successes=int(group.sum()),
                            trips_below_minus1mm=int((minimum[group]<-1).sum()),
                            trips_clear_all_times=int((minimum[group]>0).sum()),
                            trips_clear_1mm=int((minimum[group]>1).sum()),
                            median_trial_min_mm=float(np.median(minimum[group])),
                            min_mm=float(minimum[group].min()),fraction_frames_below_minus1mm=float((g< -1).mean())))
    # Each stored pose is post-step, starting at 20 ms. Include equality as a
    # failure of the strict >1 mm threshold.
    near = gaps.min(axis=2)<=1.
    first = np.where(near.any(0),near.argmax(0)+1,-1) if near.shape[1] else np.array([],int)
    edges = [0,30,100,200,500]+list(range(3000,len(near)+1,3000))
    near_counts = np.stack([near[a:b].sum(0) for a,b in zip(edges,edges[1:])],axis=1)
    dest=path.with_name(path.stem+'_clearance.json')
    dest.write_text(json.dumps(dict(seed=seed,rows=records,trials=trials.tolist(),arms=arms.tolist(),
                                   minimum_mm=minimum.tolist(),first_near_tick=first.tolist(),near_tick_edges=edges,
                                   near_ticks_per_bin=near_counts.tolist()),indent=2))
    print(records)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    analyze(p.parse_args().path)
