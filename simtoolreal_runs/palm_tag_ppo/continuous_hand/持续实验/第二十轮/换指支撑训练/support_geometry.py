"""Measure whether two fingertip pads flank the cube, using the saved hand meshes."""
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')


class PadGeometry:
    def __init__(self):
        scene = ET.parse(os.environ['GMH15_SUPPORT_SCENE']).getroot()
        scene.find('compiler').set('meshdir', os.environ['GMH15_PAD_ASSETS'])
        self.model = mj.MjModel.from_xml_string(ET.tostring(scene, encoding='unicode'))
        self.data = mj.MjData(self.model)
        model = self.model
        self.pads = []
        for finger in FINGERS:
            mesh = model.mesh('right_' + finger + '_tactile_link_0').id
            geom, = np.flatnonzero((model.geom_type == mj.mjtGeom.mjGEOM_MESH) & (model.geom_dataid == mesh))
            self.pads.append(int(geom))
        self.hand = [int(model.joint('right_%s_joint_%d' % (finger, j)).qposadr[0])
                     for finger in FINGERS for j in range(3)]
        body = model.body('cube')
        self.cube = int(body.geomadr[0])
        self.free = int(model.jnt_qposadr[body.jntadr[0]])
        np.testing.assert_allclose(model.geom_size[self.cube], [.027] * 3)
        self.line = np.empty(6)

    def measure(self, pose, joints):
        model, data = self.model, self.data
        data.qpos[self.hand] = joints
        data.qpos[self.free:self.free + 7] = pose[[0, 1, 2, 6, 3, 4, 5]]
        mj.mj_kinematics(model, data)
        gap = np.empty(5)
        radial = np.empty((5, 3))
        for i, pad in enumerate(self.pads):
            gap[i] = mj.mj_geomDistance(model, data, pad, self.cube, .25, self.line)
            radial[i] = self.line[3:] - data.geom_xpos[self.cube]
        radial /= np.linalg.norm(radial, axis=1)[:, None]
        assert np.isfinite(radial).all()
        return gap, radial[1:] @ radial[0]

    def supported(self, pose, joints):
        gap, cosine = self.measure(pose, joints)
        return (gap[0] <= .001) and np.any((gap[1:] <= .001) & (cosine <= -.5))


def compare_reference(source):
    with np.load(source) as record:
        geometry = PadGeometry()
        geometry_labels = np.array([geometry.supported(p, q) for p, q in zip(record['poses'], record['joints'])])
        expected = record['labels']
        assert expected.any() and not expected.all()
        print('independent geometry labels', int(expected.sum()), int(geometry_labels.sum()),
              int((expected != geometry_labels).sum()), '/', len(expected), flush=True)
        # Preserve the full label comparison, including both classes.
        np.testing.assert_array_equal(geometry_labels, expected)


if __name__ == '__main__':
    import sys
    compare_reference(Path(sys.argv[1]))
