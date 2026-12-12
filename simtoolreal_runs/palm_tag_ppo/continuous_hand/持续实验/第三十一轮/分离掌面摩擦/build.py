from pathlib import Path
import hashlib
here=Path(__file__).resolve().parent
base=here.parent/'uneven27_src'
def build(name,sha,edits):
    raw=(base/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sha
    txt=raw.decode()
    for s,r in edits:
        assert txt.count(s)==1,s
        txt=txt.replace(s,r)
    (here/name).write_text(txt)
s='        cube = self.gym.create_box(self.sim, .054, .054, .054, cube_options)'
c='            self.gym.create_actor(env, cube, cube_pose, "cube", i, 0)'
build('gmh15_task.py','b93ffc17e83aa64fcc55158357a4655b481a3e3ca36b718ac0d2f747192868a2',[
    (s,s+"""
        from split import twin_asset,route
        twin=twin_asset(self.gym,self.sim,cube_options)
        modes=np.load(os.environ['GMH15_PAIR_MODE'])
        assert modes.shape==(self.num_envs,) and np.all((modes>=0)&(modes<=3))"""),
    (c,"""            actor=self.gym.create_actor(env,twin if modes[i] else cube,cube_pose,'cube',i,0)
            route(self.gym,env,hand_actor,actor,selected_groups[0],int(modes[i]))""")])
s='    sim = spin_sim(total, args.steps+10)'
build('surface_handoff.py','4413cdc6e1b68355c171b96b74e0e7095b6c7ca3ef348cbebda05e8179e42f58',[(s,"""    modes=np.empty(total,dtype=int)
    assert len(layout)==4
    modes[layout]=np.arange(4)[:,None]
    mpath=root/(args.out+'_modes.npy')
    np.save(mpath,modes)
    os.environ['GMH15_PAIR_MODE']=str(mpath)
"""+s)])
