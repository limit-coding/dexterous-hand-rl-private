import numpy as np

BITS=(1<<20,1<<21)
def matrix(v):
    a=np.asarray(v,dtype=np.int64)
    return (a[:,None]&a[None,:])!=0

def assign_filters(gym,env,hand,cube,parts,disabled):
    hp=gym.get_actor_rigid_shape_properties(env,hand)
    cp=gym.get_actor_rigid_shape_properties(env,cube)
    assert len(cp)==1 and len(parts)==2
    old=[p.filter for p in hp]+[cp[0].filter]
    assert all((v&sum(BITS))==0 for v in old)
    for i,bit in zip(sorted(parts),BITS):
        assert (old[i]&old[-1])==0
        hp[i].filter |= bit if disabled else 0
        cp[0].filter |= bit
    gym.set_actor_rigid_shape_properties(env,hand,hp)
    gym.set_actor_rigid_shape_properties(env,cube,cp)
    after=matrix([p.filter for p in hp]+[cp[0].filter])
    expected=matrix(old)
    for i in parts:
        expected[-1,i]=expected[i,-1]=bool(disabled)
    np.fill_diagonal(after,False)
    np.fill_diagonal(expected,False)
    np.testing.assert_array_equal(after,expected)
