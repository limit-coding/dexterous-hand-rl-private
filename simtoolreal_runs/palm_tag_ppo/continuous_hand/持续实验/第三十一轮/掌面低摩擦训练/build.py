from pathlib import Path
import hashlib
here=Path(__file__).resolve().parent
base=here.parent/'uneven27_src/surface_handoff.py'
raw=base.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='4413cdc6e1b68355c171b96b74e0e7095b6c7ca3ef348cbebda05e8179e42f58'
s='    sim = spin_sim(total, args.steps+10)'
text=raw.decode()
assert text.count(s)==1
(here/'surface_handoff.py').write_text(text.replace(s,"""    modes=np.ones(total,dtype=int)
    if args.domain=='mixed':
        assert len(layout)==1 and n%2==0
        lanes=np.random.default_rng(np.random.SeedSequence([args.seed,27841])).permutation(n)[:n//2]
        modes[layout[0,lanes]]=2
    elif args.domain=='zero':
        modes[:]=2
    else:
        assert args.domain=='normal'
    mpath=root/(args.out+'_modes.npy')
    np.save(mpath,modes)
    os.environ['GMH15_PAIR_MODE']=str(mpath)
"""+s))
