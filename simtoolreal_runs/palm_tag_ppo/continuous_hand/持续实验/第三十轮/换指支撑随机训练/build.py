from pathlib import Path
import hashlib
here=Path(__file__).resolve().parent
base=here.parent/'palmoff29_src'
def edit(name,digest,old,new):
    raw=(base/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==digest
    text=raw.decode()
    assert text.count(old)==1
    (here/name).write_text(text.replace(old,new))
edit('gmh15_task.py','5b8d81c421bfb401f013e6f8ff447885467483bee95bf9ce052236f45eac2f59',
     'assert mask.shape==(self.num_envs,) and int(mask.sum())*2==self.num_envs',
     'assert mask.shape==(self.num_envs,) and mask.dtype==bool')
edit('surface_handoff.py','ec4325cf764d0fddce6734b622abb9cd9dece5d3e8eec21d9a864e8d50004d46',
"""    assert layout.shape==(2,n)
    mask_file=root/(args.out+'_support_mask.npy')
    np.save(mask_file,np.isin(np.arange(total),layout[1]))""","""    mask=np.zeros(total,dtype=bool)
    if args.domain=='mixed':
        assert len(layout)==1 and n%2==0
        selected=np.random.default_rng(np.random.SeedSequence([args.seed,62416])).permutation(n)[:n//2]
        mask[layout[0,selected]]=True
    elif args.domain=='off':
        mask[:]=True
    else:
        assert args.domain=='normal'
    mask_file=root/(args.out+'_support_mask.npy')
    np.save(mask_file,mask)""")
