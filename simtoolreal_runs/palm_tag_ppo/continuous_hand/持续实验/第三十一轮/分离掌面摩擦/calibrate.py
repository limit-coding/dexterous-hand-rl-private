from pathlib import Path
import json
from isaacgym import gymapi,gymtorch
import numpy as np
from split import twin_asset

def run():
    gym=gymapi.acquire_gym()
    p=gymapi.SimParams()
    p.dt=.005
    p.substeps=5
    p.up_axis=gymapi.UP_AXIS_Z
    p.gravity=gymapi.Vec3(0,0,-9.81)
    p.physx.use_gpu=True
    p.use_gpu_pipeline=True
    sim=gym.create_sim(0,-1,gymapi.SIM_PHYSX,p)
    assert sim
    try:
        fixed=gymapi.AssetOptions()
        fixed.fix_base_link=True
        plate=gym.create_box(sim,2.,.4,.04,fixed)
        moving=gymapi.AssetOptions()
        moving.density=.12/.054**3
        moving.thickness=.0001
        stock=gym.create_box(sim,.054,.054,.054,moving)
        twin=twin_asset(gym,sim,moving)
        configs=[(site,mode,angle) for site in ['palm','finger'] for mode in range(4) for angle in [0,20,42]]
        cases=np.repeat(np.arange(len(configs)),4)
        np.random.default_rng(529817).shuffle(cases)
        down=[]
        normals=[]
        for i,key in enumerate(cases):
            site,mode,angle=configs[key]
            a=np.radians(angle)
            axis=np.array([np.cos(a),0.,-np.sin(a)])
            norm=np.array([np.sin(a),0.,np.cos(a)])
            down.append(axis)
            normals.append(norm)
            env=gym.create_env(sim,gymapi.Vec3(-1.2,-1.2,0),gymapi.Vec3(1.2,1.2,2),10)
            tr=gymapi.Transform()
            tr.p=gymapi.Vec3(0.,0.,1.2)
            tr.r=gymapi.Quat.from_euler_zyx(0.,a,0.)
            h=gym.create_actor(env,plate,tr,'test_surface',i,0)
            tr.p=gymapi.Vec3(*(np.array([0,0,1.2])-.40*axis+.0475*norm))
            c=gym.create_actor(env,twin if mode else stock,tr,'cube',i,0)
            hprops=gym.get_actor_rigid_shape_properties(env,h)
            cprops=gym.get_actor_rigid_shape_properties(env,c)
            hprops[0].filter=1 if site=='palm' else 2
            hprops[0].friction=(0. if mode==2 else .1) if site=='palm' else .65
            for prop in [*hprops,*cprops]:
                prop.restitution=0
                prop.contact_offset=.0005
                prop.rest_offset=0
            cprops[0].filter=1 if mode else 0
            cprops[0].friction=.8
            if mode:
                cprops[1].filter=3 if mode==3 else 2
                cprops[1].friction=0. if mode==2 else .8
            gym.set_actor_rigid_shape_properties(env,h,hprops)
            gym.set_actor_rigid_shape_properties(env,c,cprops)
            mass=gym.get_actor_rigid_body_properties(env,c)[0].mass
            assert abs(mass-.12)<1.e-5,mass
        gym.prepare_sim(sim)
        states=gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim)).view(len(cases),2,13)
        gym.refresh_actor_root_state_tensor(sim)
        pos=states[:,1,:3].cpu().numpy().copy()
        poses=[]
        for _ in range(60):
            gym.simulate(sim)
            gym.fetch_results(sim,True)
            gym.refresh_actor_root_state_tensor(sim)
            poses.append(states[:,1,:].cpu().numpy().copy())
        x=np.array(poses)
        delta=x[-1,:,:3]-pos
        along=1000*(delta*np.array(down)).sum(1)
        normal=1000*(delta*np.array(normals)).sum(1)
        dest=Path('run/fusion_friction31_coupon')
        np.savez_compressed(dest.with_suffix('.npz'),state=x,initial=pos,case=cases)
        rows={f'{s}_{m}_{a}':dict(down=along[cases==i].tolist(),normal=normal[cases==i].tolist()) for i,(s,m,a) in enumerate(configs)}
        checks={}
        for site in ['finger','palm']:
            for angle in [0,20,42]:
                get=lambda m,k:np.array(rows[f'{site}_{m}_{angle}'][k])
                # Separating the shapes must reproduce the conventional support and finger interaction.
                checks[f'{site}_nominal_{angle}']=abs(get(1,'down').mean()-get(0,'down').mean())<4 and np.max(abs(get(1,'normal')))<4
                if site=='finger':
                    checks[f'finger_unaltered_{angle}']=all(abs(get(i,'down').mean()-get(0,'down').mean())<4 and max(abs(get(i,'normal')))<4 for i in [2,3])
                else:
                    expected=1000*.5*9.81*np.sin(np.radians(angle))*.3**2
                    checks[f'normal_only_{angle}']=np.max(abs(get(2,'normal')))<4 and np.max(abs(get(2,'down')-expected))<8
                    checks[f'unsupported_{angle}']=np.max(get(3,'normal'))< -200.
        out=dict(rows=rows,checks={k:bool(v) for k,v in checks.items()})
        dest.with_suffix('.json').write_text(json.dumps(out,indent=2))
        print(out['checks'],flush=True)
        assert all(checks.values())
    finally:gym.destroy_sim(sim)
if __name__=='__main__':run()
