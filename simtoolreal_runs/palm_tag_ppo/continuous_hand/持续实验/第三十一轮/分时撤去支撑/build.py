from pathlib import Path
import hashlib
here=Path(__file__).resolve().parent
base=here.parent/'palmoff29_src'
def build(name,sha,edits):
    raw=(base/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sha
    text=raw.decode()
    for old,new in edits:
        assert text.count(old)==1,old
        text=text.replace(old,new)
    (here/name).write_text(text)
build('gmh15_task.py','5b8d81c421bfb401f013e6f8ff447885467483bee95bf9ce052236f45eac2f59',[
    ('from collision_pair import assign_filters','from filters31 import install as assign_filters'),
    ('assert mask.shape==(self.num_envs,) and int(mask.sum())*2==self.num_envs','assert mask.shape==(self.num_envs,) and mask.dtype==bool')])
build('surface_handoff.py','ec4325cf764d0fddce6734b622abb9cd9dece5d3e8eec21d9a864e8d50004d46',[
    ('assert layout.shape==(2,n)','assert layout.shape==(6,n)'),
    ('np.save(mask_file,np.isin(np.arange(total),layout[1]))','np.save(mask_file,np.isin(np.arange(total),layout[2]))')])
