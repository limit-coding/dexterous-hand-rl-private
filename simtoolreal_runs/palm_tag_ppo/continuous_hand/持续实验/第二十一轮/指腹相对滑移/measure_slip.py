"""Track the same fingertip material point in cube-face coordinates between recorded poses."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

folder=Path(__file__).resolve().parents[1]
root=folder.parents[1]
sys.path.insert(0,str(root))
from pad_contact_review import FINGERS

ASSETS=root.parents[2]/'simtoolreal/assets/gmh15'


def geometry():
    model_xml=ET.Element('mujoco')
    ET.SubElement(model_xml,'compiler',meshdir=str(ASSETS),angle='radian')
    asset=ET.SubElement(model_xml,'asset')
    world=ET.SubElement(model_xml,'worldbody')
    urdf=ET.parse(ASSETS/'gmh15.urdf')
    for f in FINGERS:
        name=f'right_{f}_tactile_link_0'
        coll=urdf.find(f'.//link[@name="{name}"]/collision')
        for k in ('xyz','rpy'):
            np.testing.assert_allclose(np.fromstring(coll.find('origin').get(k),sep=' '),0.)
        mesh=coll.find('geometry/mesh')
        assert mesh.get('scale') is None
        ET.SubElement(asset,'mesh',name=f,file=mesh.get('filename'))
        body=ET.SubElement(world,'body',name=f)
        ET.SubElement(body,'freejoint',name=f)
        ET.SubElement(body,'geom',type='mesh',mesh=f,name=f)
    cube=ET.SubElement(world,'body',name='cube')
    ET.SubElement(cube,'freejoint',name='cube')
    ET.SubElement(cube,'geom',type='box',size='.027 .027 .027',name='cube')
    model=mj.MjModel.from_xml_string(ET.tostring(model_xml,encoding='unicode'))
    return model,mj.MjData(model)


def cube_coordinate(point, cube_pose):
    return Rotation.from_quat(cube_pose[...,3:]).inv().apply(point-cube_pose[...,:3])


def tangent_displacement(p0, p1, c0, c1, point, face_axis):
    """Relative movement, in metres, of an identified point on a rigid pad."""
    local=Rotation.from_quat(p0[:,3:]).inv().apply(point-p0[:,:3])
    next_world=Rotation.from_quat(p1[:,3:]).apply(local)+p1[:,:3]
    delta=cube_coordinate(next_world,c1)-cube_coordinate(point,c0)
    delta[np.arange(len(delta)),face_axis]=0.
    return np.linalg.norm(delta,axis=1)


def check_formula():
    q=Rotation.from_euler('xyz',[.7,-.4,1.2])
    zero=np.array([[0.,0.,0.,0.,0.,0.,1.]])
    current=np.array([[.025,.008,-.003,0.,0.,0.,1.]])
    point=np.array([[.027,.006,-.004]])
    cube=np.r_[[.13,.07,.36],q.as_quat()][None]
    pad=np.column_stack((q.apply(current[:,:3])+cube[:,:3],cube[:,3:]))
    axis=np.array([0])
    np.testing.assert_allclose(tangent_displacement(current,pad,zero,cube,point,axis),0.,atol=1e-12)
    pad[:,:3]+=q.apply([.002,.001,0.])
    np.testing.assert_allclose(tangent_displacement(current,pad,zero,cube,point,axis),.001,atol=1e-12)


def evaluate(base):
    check_formula()
    report=json.loads(base.with_suffix('.json').read_text())
    with np.load(base.with_name(base.stem+'_contacts.npz')) as saved:
        seed=int(saved['seed'])
        cubes,pads,forces,drops=[saved[k] for k in ('pose','pads','raw_force','drop')]
        names=saved['arms'].tolist()
        assert names==[r['condition'] for r in report['rows']] and saved['model_hashes'].tolist()==report['model_sha256']
    assert cubes.shape[:3]==(210,len(names),report['n']) and seed==report['seed']
    successful=[]
    model,data=geometry()
    geom=[model.geom(n).id for n in (*FINGERS,'cube')]
    addresses=[int(model.joint(n).qposadr[0]) for n in (*FINGERS,'cube')]
    line=np.empty(6)
    for arm,name in enumerate(names):
        c=cubes[:,arm]
        p=pads[:,arm]
        f=forces[:,arm]
        drop=drops[:,arm]
        end=np.where(drop.any(0),drop.argmax(0)+1,211)
        np.testing.assert_array_equal(end<211,report['rows'][arm]['drops'])
        trial_records=[]
        for lane in range(report['n']):
            # Frame index t is the state after step t+1. Exclude the first dropped frame.
            stop=min(210,end[lane]-1)
            face=np.zeros((210,5),int)
            points=np.full((210,5,3),np.nan)
            loaded=f[:,lane]>.25
            for t in range(29, stop):
                if not loaded[t].any():
                    continue
                state=np.vstack((p[t,lane],c[t,lane]))
                for adr,s in zip(addresses,state):
                    data.qpos[adr:adr+7]=s[[0,1,2,6,3,4,5]]
                mj.mj_kinematics(model,data)
                cube_rotation=Rotation.from_quat(c[t,lane,3:]).inv()
                for finger in np.flatnonzero(loaded[t]):
                    distance=mj.mj_geomDistance(model,data,geom[finger],geom[-1],.25,line)
                    if abs(distance)>.001:
                        continue
                    local_point=cube_rotation.apply(line[3:]-c[t,lane,:3])
                    mag=np.abs(local_point)
                    axis=mag.argmax()
                    # Exclude edges and contact with penetration deeper than one millimetre.
                    if np.abs(mag[axis]-.027)>.0003 or np.partition(mag,1)[1]>.0255:
                        continue
                    face[t,finger]=int(np.sign(local_point[axis]))*(axis+1)
                    points[t,finger]=line[:3]
            dticks,fingers=np.nonzero((face[:-1]!=0)&(face[1:]==face[:-1]))
            speed=tangent_displacement(p[dticks,lane,fingers],p[dticks+1,lane,fingers],
                                       c[dticks,lane],c[dticks+1,lane],points[dticks,fingers],
                                       abs(face[dticks,fingers])-1)*50000 if len(dticks) else np.array([])
            windows={}
            for key,start,finish in [('first',29,69),('next',69,209)]:
                ids=(dticks>=start)&(dticks<finish)
                values=speed[ids]
                length=max(0,min(finish,stop-1)-start)
                windows[key]=dict(live_intervals=int(length),loaded_pairs=int((loaded[start:start+length]&loaded[start+1:start+length+1]).sum()),
                                  measurable_pairs=int(ids.sum()),median_mm_s=float(np.median(values)) if len(values) else None,
                                  p90_mm_s=float(np.quantile(values,.9)) if len(values) else None)
            trial_records.append(dict(drop_tick=int(end[lane]) if end[lane]<=210 else None, windows=windows))
        successful.append(dict(condition=name,episodes=trial_records))
    output=base.with_name(base.stem+'_slip.json')
    output.write_text(json.dumps(dict(seed=seed,rows=successful),indent=2,allow_nan=False))
    print([(r['condition'],sum(e['windows']['first']['measurable_pairs'] for e in r['episodes'])) for r in successful],flush=True)


if __name__=='__main__':
    evaluate(Path(sys.argv[1]))
