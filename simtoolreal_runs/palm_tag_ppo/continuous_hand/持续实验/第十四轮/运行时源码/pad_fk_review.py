"""Compare logged PhysX relative link poses to forward kinematics of the video scene."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from pad_contact_review import FINGERS, geometry


def check(path):
    sim = json.loads(path.read_text())
    m, data, _, _, qadr, _, _ = geometry()
    urdf = Path(__file__).resolve().parents[3] / 'simtoolreal/assets/gmh15/gmh15.urdf'
    xml = ET.parse(urdf)
    joints = [f'right_{f}_joint_{i}' for f in FINGERS for i in range(3)]
    assert joints == sim['canonical_joints']
    axis_error = max(np.linalg.norm(m.joint(j).axis - np.fromstring(
        xml.find(f'.//joint[@name="{j}"]/axis').get('xyz'), sep=' ')) for j in joints)
    rows = []
    for sample in sim['fk_samples']:
        data.qpos[qadr] = sample['joints']
        mujoco.mj_kinematics(m, data)
        palm = np.array(sample['palm'])
        if np.linalg.norm(palm[3:]) < .5:
            raise ValueError(f"Missing palm pose at {sample['tick']}")
        ref = Rotation.from_matrix(data.xmat[1].reshape(3,3))
        world = Rotation.from_quat(palm[3:]) * ref.inv()
        for i, finger in enumerate(FINGERS):
            shell = m.body(f'right_{finger}_link_2').id
            shell_pos = data.xpos[shell]
            shell_rot = Rotation.from_matrix(data.xmat[shell].reshape(3,3))
            origin = xml.find(f'.//joint[@name="right_{finger}_tactile_joint_0"]/origin')
            xyz = np.fromstring(origin.get('xyz'), sep=' ')
            rpy = np.fromstring(origin.get('rpy'), sep=' ')
            pairs = [('shell', shell_pos, shell_rot, sample['tips'][i])]
            if sim['split']:
                pairs.append(('pad', shell_pos + shell_rot.apply(xyz),
                              shell_rot * Rotation.from_euler('xyz',rpy), sample['pads'][i]))
            for part, pos, rot, observed in pairs:
                pred = world.apply(pos - data.xpos[1]) + palm[:3]
                angle = ((world * rot).inv() * Rotation.from_quat(observed[3:])).magnitude()
                rows.append(dict(tick=sample['tick'], finger=finger, part=part,
                                 mm=float(1000*np.linalg.norm(pred-observed[:3])),
                                 deg=float(np.rad2deg(angle))))
    return dict(source=path.name, axis_max_abs_norm=float(axis_error), rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('reports',nargs='+',type=Path)
    args=parser.parse_args()
    results=[check(path) for path in args.reports]
    args.output.write_text(json.dumps(results,indent=2,allow_nan=False))
    for r in results:
        print(r['source'],r['axis_max_abs_norm'])
        for part in ['shell','pad']:
            group=[row for row in r['rows'] if row['part']==part and row['tick']>0]
            if group:
                print(part,max(x['mm'] for x in group),max(x['deg'] for x in group))
