"""Set selected shape coefficients and verify that other material and filter bits match."""
import numpy as np

def set_surface(gym,env,actor,selected,coefficient):
    props=gym.get_actor_rigid_shape_properties(env,actor)
    old=[(float(p.friction),int(p.filter)) for p in props]
    assert selected and all(0<=i<len(props) for i in selected)
    for i in selected:
        assert abs(old[i][0]-.8)<1e-5
        props[i].friction=coefficient
    # Use identical writes in the control and changed conditions.
    gym.set_actor_rigid_shape_properties(env,actor,props)
    reread=gym.get_actor_rigid_shape_properties(env,actor)
    for i,(p,(prior,mask)) in enumerate(zip(reread,old)):
        assert p.filter==mask and abs(p.friction-(coefficient if i in selected else prior))<1e-5

def fixed_hand_surfaces(sim,env):
    actor=sim.gym.find_actor_handle(env,'gmh15')
    ranges=sim.gym.get_actor_rigid_body_shape_indices(env,actor)
    selected=set()
    for name in ('right_palm_link','right_index_camera_link_0'):
        j=sim.gym.find_actor_rigid_body_handle(env,actor,name)
        assert j>=0 and sim.pad_body_names[j]==name and ranges[j].count>=1
        r=ranges[j]
        selected.update(range(r.start,r.start+r.count))
    return actor,selected
