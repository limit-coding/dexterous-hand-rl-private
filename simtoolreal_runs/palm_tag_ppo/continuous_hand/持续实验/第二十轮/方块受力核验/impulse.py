"""Infer the simulated mass and diagonal moments from free-body velocity changes."""
import json
from pathlib import Path
from types import SimpleNamespace

from isaacgym import gymapi, gymtorch
import numpy as np
import torch
from cube_dynamics import set_cube_dynamics


def run():
    gym = gymapi.acquire_gym()
    params = gymapi.SimParams()
    params.dt = .01
    params.substeps = 5
    params.up_axis = gymapi.UP_AXIS_Z
    params.gravity = gymapi.Vec3(0., 0., 0.)
    params.physx.use_gpu = True
    params.use_gpu_pipeline = True
    sim = gym.create_sim(0, -1, gymapi.SIM_PHYSX, params)
    assert sim
    try:
        stock = .12
        uniform = np.full(3, stock * .054**2 / 6)
        spec = json.loads(Path('run/printed_cube_inertia.json').read_text())
        printed = spec['slicer_mass_g'] / 1000
        moments = printed * .054**2 / 6 * np.asarray(spec['diag_ratios_to_uniform'])
        conditions = [
            ('stock', 'asset', stock, uniform), ('double_asset', 'asset', 2*stock, 2*uniform),
            ('stock_after', 'after', stock, uniform),
            ('printed_before', 'before', printed, moments), ('printed_after', 'after', printed, moments),
            ('double_before', 'before', 2*stock, 2*uniform), ('double_after', 'after', 2*stock, 2*uniform),
        ]
        assets = {}
        for mass in [stock, 2*stock]:
            opt = gymapi.AssetOptions()
            opt.density = mass / .054**3
            opt.linear_damping = opt.angular_damping = 0.
            assets[mass] = gym.create_box(sim, .054, .054, .054, opt)
        axes = np.vstack((np.eye(3), -np.eye(3), np.zeros((1, 3))))
        envs = []
        layout = np.arange(len(conditions) * len(axes)).reshape(len(conditions), len(axes))
        for ids, (_, mode, mass, _) in zip(layout, conditions):
            for lane in ids:
                env = gym.create_env(sim, gymapi.Vec3(-.5, -.5, 0), gymapi.Vec3(.5, .5, 1), 7)
                transform = gymapi.Transform()
                transform.p = gymapi.Vec3(0., 0., .6)
                gym.create_actor(env, assets[mass if mode == 'asset' else stock], transform, 'cube', int(lane), 0)
                envs.append(env)
        wrapper = SimpleNamespace(gym=gym, envs=envs)

        def assign(timing):
            for ids, (_, mode, mass, inertia) in zip(layout, conditions):
                if timing == mode:
                    set_cube_dynamics(wrapper, [ids], [mass], [inertia], [True])

        assign('before')
        gym.prepare_sim(sim)
        root = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim)).view(-1, 13)
        assign('after')
        direction = torch.tensor(np.tile(axes, (len(conditions), 1)), dtype=torch.float32, device=root.device)
        force, torque = direction * stock, direction * float(uniform[0])
        gym.refresh_actor_root_state_tensor(sim)
        start = root[:, 7:].cpu().numpy().copy()
        samples = []
        for t in range(25):
            f, tau = (force, torque) if t < 10 or t >= 15 else (force * 0, torque * 0)
            ok = gym.apply_rigid_body_force_tensors(sim, gymtorch.unwrap_tensor(f), gymtorch.unwrap_tensor(tau), gymapi.ENV_SPACE)
            assert ok
            gym.simulate(sim)
            gym.fetch_results(sim, True)
            gym.refresh_actor_root_state_tensor(sim)
            samples.append(root[:, 7:].cpu().numpy().copy() - start)
        record = []
        for ids, (name, mode, mass, inertia) in zip(layout, conditions):
            recent = samples[24][ids] - samples[14][ids]
            first_linear = (samples[0][ids, :3]*axes).sum(1)
            first_angular = (samples[0][ids, 3:]*axes).sum(1)
            end = samples[9][ids]
            speed = (end[:, :3]*axes).sum(1)
            angular = (end[:, 3:]*axes).sum(1)
            np.testing.assert_allclose(end[-1], 0., atol=1e-6)
            assert np.all(speed[:-1]>0) and np.all(angular[:-1]>0)
            inferred_mass = (stock*params.dt*10/speed[:-1]).reshape(2,3)
            inferred_moment = (uniform[0]*params.dt*10/angular[:-1]).reshape(2,3)
            late_mass = (stock*params.dt*10/(recent[:, :3]*axes).sum(1)[:-1]).reshape(2, 3)
            late_moment = (uniform[0]*params.dt*10/(recent[:, 3:]*axes).sum(1)[:-1]).reshape(2, 3)
            gain = (np.array(samples)[:, ids[:-1], :3] * axes[None, :-1]).sum(2)
            step_gain = np.diff(gain, axis=0, prepend=np.zeros_like(gain[:1])) / (stock*params.dt/mass)
            record.append(dict(first_linear_gain=(first_linear[:-1]/(stock*params.dt/mass)).tolist(),
                               first_angular_gain=(first_angular[:-1]/(uniform[0]*params.dt/np.tile(inertia,2))).tolist(),
                               per_step_linear_gain=step_gain.mean(1).tolist(),
                               late_mass_relerr=float(np.max(abs(late_mass/mass-1))),
                               late_moment_relerr=float(np.max(abs(late_moment/inertia-1))),
                               settled_inferred_kg=late_mass.tolist(), settled_inferred_kg_m2=late_moment.tolist(),name=name, mode=mode, target_kg=mass, target_kg_m2=inertia.tolist(),
                               inferred_kg=inferred_mass.tolist(), inferred_kg_m2=inferred_moment.tolist(),
                               mass_relerr=float(np.max(abs(inferred_mass/mass-1))),
                               moment_relerr=float(np.max(abs(inferred_moment/inertia-1)))))
        dest = Path('run/fusion_impulse20.json')
        dest.write_text(json.dumps(dict(rows=record, axes=axes.tolist(), phases_steps=[10,5,10],step_seconds=params.dt), indent=2, allow_nan=False))
        for r in record:
            print(r['name'], r['inferred_kg'][0], r['inferred_kg_m2'][0], r['mass_relerr'], r['moment_relerr'], flush=True)
        for r in record:
            print("pulse onset, later pulse relerr", r['name'], np.round(r['per_step_linear_gain'][:3],4), r['late_mass_relerr'], r['late_moment_relerr'], flush=True)
        assert all(r['mass_relerr'] < .001 and r['moment_relerr'] < .001 for r in record if r['mode'] == 'asset')
    finally:
        gym.destroy_sim(sim)


if __name__ == '__main__':
    run()
