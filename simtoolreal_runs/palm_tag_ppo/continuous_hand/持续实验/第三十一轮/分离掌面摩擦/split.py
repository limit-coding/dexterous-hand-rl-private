from pathlib import Path
import numpy as np

def twin_asset(gym,sim,options):
    here=Path(__file__).resolve().parent
    a=gym.load_asset(sim,str(here),'twin.urdf',options)
    assert gym.get_asset_rigid_body_count(a)==1 and gym.get_asset_rigid_shape_count(a)==2
    p=gym.get_asset_rigid_shape_properties(a)
    for s in p:
        s.friction=.8
        s.restitution=0.
        s.contact_offset=.0005
        s.rest_offset=0.
    gym.set_asset_rigid_shape_properties(a,p)
    return a

def pair_matrix(mask):
    a=np.array(mask,dtype=np.int64)
    noncoll=(a[None,:]&a[:,None])!=0
    np.fill_diagonal(noncoll,False)
    return noncoll

def route(gym,env,hand,cube,palm,mode):
    hp=gym.get_actor_rigid_shape_properties(env,hand)
    cp=gym.get_actor_rigid_shape_properties(env,cube)
    before=[p.filter for p in hp]
    used=int(np.bitwise_or.reduce(before))
    free=[1<<i for i in range(30) if not used&(1<<i)]
    # Unique bits on the fixed pieces keep their original self collisions intact.
    pm=0
    for i in sorted(palm):
        b=free.pop()
        pm|=b
        hp[i].filter|=b
        if mode==2:hp[i].friction=0.
    palm_original=int(np.bitwise_or.reduce([before[i] for i in palm]))
    fm=used&~palm_original
    for i in range(len(hp)):
        if i not in palm and not hp[i].filter&fm:
            bit=free.pop()
            hp[i].filter|=bit
            fm|=bit
    assert len(cp)==(1 if mode==0 else 2)
    if mode:
        cp[0].filter=pm
        cp[1].filter=fm|(pm if mode==3 else 0)
        cp[1].friction=0. if mode==2 else .8
    gym.set_actor_rigid_shape_properties(env,hand,hp)
    gym.set_actor_rigid_shape_properties(env,cube,cp)
    hp=gym.get_actor_rigid_shape_properties(env,hand)
    cp=gym.get_actor_rigid_shape_properties(env,cube)
    np.testing.assert_array_equal(pair_matrix([v.filter for v in hp]),pair_matrix(before))
    for i,h in enumerate(hp):
        active=[j for j,s in enumerate(cp) if not (s.filter&h.filter)]
        expect=[0] if not mode or i not in palm else ([] if mode==3 else [1])
        assert active==expect,(mode,i,active,expect)
        if i in palm:
            assert abs(h.friction-(0. if mode==2 else .1))<1e-5
    assert abs(cp[0].friction-.8)<1e-5
    if mode:assert abs(cp[1].friction-(0. if mode==2 else .8))<1e-5
