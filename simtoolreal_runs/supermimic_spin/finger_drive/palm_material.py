"""One rigid cube with coincident, mutually exclusive collision surfaces for fingers and palm."""
import inspect
from pathlib import Path
import textwrap
import numpy as np
import physics

def install_cube():
    base=physics.GMH15Cube
    original=base.create_sim
    src=textwrap.dedent(inspect.getsource(original))
    old='self.gym.create_box(self.sim, .054, .054, .054, cube_options)'
    assert src.count(old)==1
    src=src.replace(old,'self.gym.load_asset(self.sim, audit_directory, "split_cube.urdf", cube_options)')
    apply_props='    self.gym.set_asset_rigid_shape_properties(cube, cube_props)'
    assert src.count(apply_props)==1
    src=src.replace(apply_props,'    assert len(cube_props)==2\n'
                    '    cube_props[1].contact_offset=cube_props[0].contact_offset\n'
                    '    cube_props[1].rest_offset=cube_props[0].rest_offset\n'+apply_props)
    # Preserve the original super() target in this isolated factory method.
    src=src.replace('super().create_sim','super(original_task, self).create_sim')
    scope=dict(original.__globals__,audit_directory=str(Path(__file__).resolve().parent),original_task=base)
    exec(src,scope)
    physics.GMH15Cube=type('PalmMaterialTask',(base,),dict(create_sim=scope['create_sim']))

def set_palm_surface(sim,idx,mu):
    g,h=sim.gym,sim.envs[idx]
    names=g.get_actor_rigid_body_names(h,0)
    spans=g.get_actor_rigid_body_shape_indices(h,0)
    a=g.get_actor_rigid_shape_properties(h,0)
    b=g.get_actor_rigid_shape_properties(h,1)
    assert len(b)==2 and len(names)<=16
    assert abs(g.get_actor_rigid_body_properties(h,1)[0].mass-.12)<1e-5
    original=[v.filter for v in a]
    finger,palm=b[0],b[1]
    finger.friction=.8
    palm.friction=mu
    palm_flags=set()
    owners={}
    for index,(name,span) in enumerate(zip(names,spans)):
        bit=1<<(15+index)
        is_palm=name=='right_palm_link'
        for j in range(span.start,span.start+span.count):
            owners[j]=index
            a[j].filter |=bit
            a[j].friction=mu if is_palm else .8
            if is_palm: palm_flags.add(j)
        if is_palm: finger.filter |=bit
        else: palm.filter |=bit
    g.set_actor_rigid_shape_properties(h,0,a)
    g.set_actor_rigid_shape_properties(h,1,b)
    a=g.get_actor_rigid_shape_properties(h,0);b=g.get_actor_rigid_shape_properties(h,1)
    assert all(bool(x.filter & b[0].filter)==(j in palm_flags) and bool(x.filter & b[1].filter)==(j not in palm_flags) for j,x in enumerate(a))
    assert all(bool(x.filter & y.filter)==bool(original[j] & original[k]) for j,x in enumerate(a) for k,y in enumerate(a) if owners[j]!=owners[k])
    assert np.allclose([v.friction for v in b],[.8,mu])
