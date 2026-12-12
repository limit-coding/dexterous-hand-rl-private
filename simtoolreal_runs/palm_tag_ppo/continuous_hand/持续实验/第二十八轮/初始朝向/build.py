"""Keep nonidentity spawn rotations consistent from PhysX creation through trace scoring."""
import hashlib
from pathlib import Path

src = Path(__file__).resolve().parent
base = src.parent
def derive(module, expected, replacements):
    original = base / module
    text = original.read_text()
    assert hashlib.sha256(original.read_bytes()).hexdigest() == expected
    for old, new in replacements:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (src / original.name).write_text(text)

derive('fingermat20_src/gmh15_task.py', 'f5ab0c723903ff92dbe36fc1a8ae34627fcef6d0034620b15dc724d4ef8451a3', [
    ('        cube_pose = gymapi.Transform()', '''        cube_pose = gymapi.Transform()
        self.spawn_quats = np.load(os.environ['GMH15_ORIENTATION_FILE'])
        assert self.spawn_quats.shape == (self.num_envs, 4)
        np.testing.assert_allclose(np.linalg.norm(self.spawn_quats, axis=1), 1., atol=1.e-7)'''),
    ('            self.gym.create_actor(env, cube, cube_pose,', '''            cube_pose.r = gymapi.Quat(*self.spawn_quats[i])
            self.gym.create_actor(env, cube, cube_pose,'''),
    ('        self.root_states[ids, 1, 6] = 1', '''        quat = torch.as_tensor(self.spawn_quats, dtype=self.root_states.dtype, device=self.device)
        self.root_states[ids, 1, 3:7] = quat[ids]''')])
derive('fingermat20_src/surface_handoff.py', '156a2e385ce3aa7e023ccb09dd6ce7b2f02cb069cbc8f5b1f139fd6caf555439', [
    ('    sim = spin_sim(total, args.steps+10)', '''    from angles import quaternions
    assert args.setter == 'spawn' and initial_quats is None and minute_callback is None
    requested = quaternions(args.seed, n)
    ordered = np.empty((total, 4))
    ordered[layout] = requested
    orientations = root / (args.out + '_created_quats.npy')
    np.save(orientations, ordered)
    os.environ['GMH15_ORIENTATION_FILE'] = str(orientations)
    sim = spin_sim(total, args.steps+10)'''),
    ('    flat_quats = None', '''    flat_quats = sim.prev_cube_quat.cpu().numpy().copy()
    np.testing.assert_allclose(flat_quats[layout], requested, atol=1.e-7)'''),
    ('np.broadcast_to([0,0,0,1],initial[:,:,3:].shape)', 'requested'),
    ('            np.testing.assert_allclose(body_states[-1][:,:,:3]', '''            np.testing.assert_allclose(np.abs(np.sum(body_states[-1][:,:,3:7]*debug[-1][:,:,3:7],axis=2)),1.,atol=2.e-5)
            np.testing.assert_allclose(body_states[-1][:,:,:3]''')])
derive('fixturelong20_src/gates.py', '82b0bb109b2923dab390ebed6e0de11ecaf4c751519e8aef2880e2d4669c1dc9', [
    ("        pose,layout=saved['pose'],saved['layout']", "        initial_quats=saved['initial_quats']\n        pose,layout=saved['pose'],saved['layout']"),
    ('np.tile([0.,0.,0.,1.],(1,m,1))', 'initial_quats[None,batch,:]')])
