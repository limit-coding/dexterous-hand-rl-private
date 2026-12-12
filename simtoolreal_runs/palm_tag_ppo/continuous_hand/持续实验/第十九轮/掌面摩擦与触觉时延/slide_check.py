"""Calibrate material response with a tilted rigid coupon and the 54 mm sliding cube."""
import argparse
import json
from pathlib import Path
from isaacgym import gymapi,gymtorch
import numpy as np
from surface_friction import set_surface

def check(assignment):
    gym=gymapi.acquire_gym()
    params=gymapi.SimParams()
    params.dt=.01
    params.substeps=5
    params.up_axis=gymapi.UP_AXIS_Z
    params.gravity=gymapi.Vec3(0,0,-9.81)
    params.physx.use_gpu=True
    params.use_gpu_pipeline=True
    sim=gym.create_sim(0,-1,gymapi.SIM_PHYSX,params)
    assert sim
    try:
        fixed=gymapi.AssetOptions();fixed.fix_base_link=True
        coupons={mu:gym.create_box(sim,2.,.4,.04,fixed) for mu in (.8,.1)}
        block=gymapi.AssetOptions();block.density=.12/.054**3
        cube=gym.create_box(sim,.054,.054,.054,block)
        for asset,mu in [(cube,.8)]+[(asset,mu if assignment=="asset" else .8) for mu,asset in coupons.items()]:
            shapes=gym.get_asset_rigid_shape_properties(asset)
            for s in shapes:
                s.friction=mu;s.restitution=0;s.contact_offset=.0005;s.rest_offset=0.
            gym.set_asset_rigid_shape_properties(asset,shapes)
        order=np.random.default_rng(572891).permutation(24)
        specs=[(angle,mu) for angle in (0.,42.) for mu in (.8,.1) for _ in range(6)]
        jobs=[]
        for i,k in enumerate(order):
            theta,mu=specs[k]
            r=np.deg2rad(theta)
            orientation=gymapi.Quat.from_euler_zyx(0.,r,0.)
            down=np.array([np.cos(r),0.,-np.sin(r)])
            normal=np.array([np.sin(r),0.,np.cos(r)])
            env=gym.create_env(sim,gymapi.Vec3(-1.2,-1.2,0),gymapi.Vec3(1.2,1.2,2),5)
            base=np.array([0.,0.,1.2])
            p=gymapi.Transform();p.p=gymapi.Vec3(*base);p.r=orientation
            support=gym.create_actor(env,coupons[mu],p,'coupon',i,0)
            pos=base-.40*down+.048*normal
            p=gymapi.Transform();p.p=gymapi.Vec3(*pos);p.r=orientation
            gym.create_actor(env,cube,p,'cube',i,0)
            jobs.append((env,support,mu,down,theta))
        if assignment=='before_prepare':
            for env,actor,mu,_,_ in jobs:
                set_surface(gym,env,actor,{0},mu)
        gym.prepare_sim(sim)
        states=gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim)).view(24,2,13)
        for env,actor,mu,_,_ in jobs:
            if assignment=='after_prepare':
                set_surface(gym,env,actor,{0},mu)
            assert abs(gym.get_actor_rigid_shape_properties(env,actor)[0].friction-mu)<1e-5
        gym.refresh_actor_root_state_tensor(sim)
        p0=states[:,1,:3].cpu().numpy().copy()
        traces=[]
        for tick in range(30):
            gym.simulate(sim);gym.fetch_results(sim,True)
            gym.refresh_actor_root_state_tensor(sim)
            traces.append(states[:,1,:].cpu().numpy().copy())
        trace=np.array(traces)
        down=np.array([x[3] for x in jobs])
        displacements=1000*((trace[:,:,:3]-p0[None])*down[None]).sum(2)
        rows=[]
        for angle in (0.,42.):
            for mu in (.8,.1):
                ids=[i for i,j in enumerate(jobs) if j[2]==mu and j[4]==angle]
                rows.append(dict(angle=angle,coefficient=mu,distances_mm=displacements[-1,ids].tolist()))
        dest=Path('run/fusion_surface19_coupon_'+assignment+'.json')
        output=dict(assignment=assignment,seconds=.30,rows=rows)
        dest.write_text(json.dumps(output,indent=2));print(output,flush=True)
        assert max(abs(v) for r in rows[:2] for v in r['distances_mm'])<1
        assert min(rows[3]['distances_mm'])>max(rows[2]['distances_mm'])+10
        dest.with_name(dest.stem+'_verified.json').write_text(json.dumps(output,indent=2))
    finally:
        gym.destroy_sim(sim)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--assignment',choices=['asset','before_prepare','after_prepare'],required=True)
    check(p.parse_args().assignment)
