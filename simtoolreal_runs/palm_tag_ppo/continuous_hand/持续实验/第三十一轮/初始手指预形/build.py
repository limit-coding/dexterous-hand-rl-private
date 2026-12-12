from pathlib import Path
import hashlib
here=Path(__file__).resolve().parent
base=here.parent/'uneven27_src'
def build(name,sha,edits):
    buf=(base/name).read_bytes()
    assert hashlib.sha256(buf).hexdigest()==sha
    text=buf.decode()
    for src,dest in edits:
        assert text.count(src)==1,src
        text=text.replace(src,dest)
    (here/name).write_text(text)
s='self.initial_joints = self.closure_to_joints(self.initial_closure.unsqueeze(0))[0]'
build('gmh15_task.py','b93ffc17e83aa64fcc55158357a4655b481a3e3ca36b718ac0d2f747192868a2',[(s,s+"""
        closures=np.load(os.environ['GMH15_FINGER_START'])
        assert closures.shape==(self.num_envs,7)
        self.lane_closure=self.tensor(closures)
        self.lane_joints=self.closure_to_joints(self.lane_closure)"""),
('self.dof_states[ids, :, 0] = self.initial_joints','self.dof_states[ids, :, 0] = self.lane_joints[ids]'),
('self.targets[ids] = self.initial_joints','self.targets[ids] = self.lane_joints[ids]'),
('self.motor_targets[ids] = self.initial_closure','self.motor_targets[ids] = self.lane_closure[ids]')])
s='    sim = spin_sim(total, args.steps+10)'
build('surface_handoff.py','4413cdc6e1b68355c171b96b74e0e7095b6c7ca3ef348cbebda05e8179e42f58',[(s,"""    closure=np.empty((total,7))
    closure[layout]=np.asarray(args.start_closures)[:,None,:]
    start_path=root/(args.out+'_closure.npy')
    np.save(start_path,closure)
    os.environ['GMH15_FINGER_START']=str(start_path)
"""+s),
('np.testing.assert_allclose(initial_joints,np.broadcast_to(initial_joints[0],initial_joints.shape),atol=1.e-7)',"""expected_joints=np.asarray(args.start_joints)[:,None,:]
    np.testing.assert_allclose(initial_joints,np.broadcast_to(expected_joints,initial_joints.shape),atol=2.e-6)
    np.testing.assert_allclose(sim.motor_targets.cpu().numpy(),closure,atol=3.e-7)
    np.testing.assert_allclose(sim.targets[:,sim.canonical_indices].cpu().numpy()[layout],initial_joints,atol=2.e-6)""")])
