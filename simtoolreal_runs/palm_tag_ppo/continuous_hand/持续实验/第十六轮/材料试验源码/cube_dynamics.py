"""Write and verify the mass and inertia of each simulated 54 mm cube."""
import numpy as np


def set_cube_dynamics(sim,layout,masses,inertias,force_write=None):
    checks=[]
    for arm,ids in enumerate(layout):
        for lane in ids:
            env=sim.envs[lane]
            cube=sim.gym.find_actor_handle(env,'cube')
            props=sim.gym.get_actor_rigid_body_properties(env,cube)
            assert len(props)==1 and abs(props[0].mass-.12)<1.e-5
            inertia=props[0].inertia
            intrinsic=[inertia.x.x,inertia.y.y,inertia.z.z]
            np.testing.assert_allclose(intrinsic,np.full(3,.12*.054**2/6),rtol=.001,atol=1.e-8)
            if (force_write is not None and force_write[arm]) or abs(masses[arm]-.12)>1.e-7 or not np.allclose(inertias[arm],intrinsic,rtol=1.e-5,atol=1.e-10):
                props[0].mass=masses[arm]
                props[0].inertia.x.x,props[0].inertia.y.y,props[0].inertia.z.z=map(float,inertias[arm])
                sim.gym.set_actor_rigid_body_properties(env,cube,props,False)
            checks.append((env,cube,arm))
    for env,cube,arm in checks:
        body=sim.gym.get_actor_rigid_body_properties(env,cube)[0]
        inertia=body.inertia
        assert abs(body.mass-masses[arm])<1.e-6
        np.testing.assert_allclose([inertia.x.x,inertia.y.y,inertia.z.z],inertias[arm],rtol=1.e-4)
    print('verified masses and diagonal moments',list(zip(masses,[v.tolist() for v in inertias])),flush=True)
