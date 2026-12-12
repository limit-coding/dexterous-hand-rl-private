"""Mark each fixed surface individually and toggle only the cube shape during simulation."""
import numpy as np
from collision_pair import BITS,matrix

def set_cube(gym,env,cube,disabled):
    props=gym.get_actor_rigid_shape_properties(env,cube)
    assert len(props)==1
    bits=sum(BITS)
    old=props[0].filter
    props[0].filter=(old&~bits)|(bits if disabled else 0)
    gym.set_actor_rigid_shape_properties(env,cube,props)
    read=gym.get_actor_rigid_shape_properties(env,cube)[0].filter
    assert read==props[0].filter
    return read

def install(gym,env,hand,cube,parts,disabled):
    hp=gym.get_actor_rigid_shape_properties(env,hand)
    cp=gym.get_actor_rigid_shape_properties(env,cube)
    old=[p.filter for p in hp]+[cp[0].filter]
    assert len(cp)==1 and len(parts)==2 and all((v&sum(BITS))==0 for v in old)
    for i,bit in zip(sorted(parts),BITS):
        assert old[i]&old[-1]==0
        hp[i].filter|=bit
    gym.set_actor_rigid_shape_properties(env,hand,hp)
    cube_filter=set_cube(gym,env,cube,disabled)
    hp=gym.get_actor_rigid_shape_properties(env,hand)
    actual=matrix([p.filter for p in hp]+[cube_filter])
    expected=matrix(old)
    for i in parts:
        expected[-1,i]=expected[i,-1]=bool(disabled)
    np.fill_diagonal(actual,False)
    np.fill_diagonal(expected,False)
    np.testing.assert_array_equal(actual,expected)
