"""Offline distance from the cube to the fixed palm mesh along recorded PhysX trajectories."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np


def mesh_gaps(recorded, keep):
    here = Path(__file__).resolve().parent
    scene = ET.parse(here.parent / 'camera_scene.xml').getroot()
    asset_dir = here.parents[2] / 'simtoolreal/assets/gmh15'
    scene.find('compiler').set('meshdir', str(asset_dir))
    model = mj.MjModel.from_xml_string(ET.tostring(scene, encoding='unicode'))
    data = mj.MjData(model)
    meshes = np.flatnonzero((model.geom_type == mj.mjtGeom.mjGEOM_MESH) &
                            (model.geom_dataid == model.mesh('right_palm_link').id))
    assert meshes.size == 1
    palm = int(meshes[0])
    cube_body = model.body('cube')
    cube = int(cube_body.geomadr[0])
    assert np.allclose(model.geom_size[cube], .027)
    address = int(model.jnt_qposadr[cube_body.jntadr[0]])
    gaps = np.full(recorded.shape[:2], np.nan, np.float32)
    for j in np.flatnonzero(keep):
        frames = recorded[:,j]
        for t, frame in enumerate(frames):
            data.qpos[address:address+7] = frame[[0,1,2,6,3,4,5]]
            mj.mj_kinematics(model, data)
            gaps[t,j] = 1000 * mj.mj_geomDistance(model, data, palm, cube, .25, None)
            if t == 0:
                mj.mj_forward(model, data)
                full = 1000 * mj.mj_geomDistance(model, data, palm, cube, .25, None)
                assert abs(full - gaps[t,j]) < .0001
    return gaps


def clearance(report_path, out, arm=0):
    report = json.loads(report_path.read_text())
    row = report['rows'][arm]
    ok = np.array(row['passed'])
    dropped = np.array(row['drops'])
    with np.load(report_path.with_name(report_path.stem + '_trace.npz')) as z:
        lane = z['layout'][arm]
        # Full 50 Hz nominal non-drop trials including unsuccessful turns.
        recorded = z['pose'][:, lane]
    keep = ~dropped & ~np.asarray(row['invalid'])
    gaps = mesh_gaps(recorded, keep)
    np.savez_compressed(out.with_suffix('.npz'), gap_mm=gaps, lane=lane, kept=keep, passed=ok)
    rows = []
    for label, group in [('all_kept',keep),('passed',ok),('failed_kept',keep & ~ok)]:
        if group.any():
            a = gaps[:,group]
            rows.append(dict(group=label,n=int(group.sum()),min_mm=float(a.min()),
                             median_min_mm=float(np.median(a.min(0))),trials_within_2mm=int((a.min(0)<=2).sum()),
                             frames_within_2mm=float((a<=2).mean()),median_mm=float(np.median(a)),
                             trials_below_minus_1mm=int((a.min(0)<-1).sum()),
                             trials_below_minus_3mm=int((a.min(0)<-3).sum()),
                             frames_below_minus_1mm=float((a < -1).mean())))
    out.with_suffix('.json').write_text(json.dumps(dict(source=report_path.name,arm=arm,rows=rows),indent=2))
    print(rows,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--arm',type=int,default=0)
    opts = p.parse_args()
    clearance(opts.report,opts.out,opts.arm)
