"""Build experiment-local simulator copies. Filters are written before scene preparation."""
from pathlib import Path
import hashlib

here=Path(__file__).resolve().parent
base=here.parent/'uneven27_src'
def transform(name,digest,edits):
    raw=(base/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==digest
    code=raw.decode()
    for before,after in edits:
        assert code.count(before)==1,before
        code=code.replace(before,after)
    (here/name).write_text(code)

mark="    sim = spin_sim(total, args.steps+10)"
transform('surface_handoff.py','4413cdc6e1b68355c171b96b74e0e7095b6c7ca3ef348cbebda05e8179e42f58',[(mark,"""    assert layout.shape==(2,n)
    mask_file=root/(args.out+'_support_mask.npy')
    np.save(mask_file,np.isin(np.arange(total),layout[1]))
    os.environ['GMH15_SUPPORT_MASK']=str(mask_file)
"""+mark)])
before='            self.gym.create_actor(env, cube, cube_pose, "cube", i, 0)'
transform('gmh15_task.py','b93ffc17e83aa64fcc55158357a4655b481a3e3ca36b718ac0d2f747192868a2',[
    ('        selected_groups = shape_groups(names, ranges)',"""        from collision_pair import assign_filters
        mask=np.load(os.environ['GMH15_SUPPORT_MASK'])
        assert mask.shape==(self.num_envs,) and int(mask.sum())*2==self.num_envs
        selected_groups = shape_groups(names, ranges)"""),
    (before,before.replace('self.gym.create_actor','cube_actor=self.gym.create_actor')+"""
            assign_filters(self.gym,env,hand_actor,cube_actor,selected_groups[0],mask[i])""")])
