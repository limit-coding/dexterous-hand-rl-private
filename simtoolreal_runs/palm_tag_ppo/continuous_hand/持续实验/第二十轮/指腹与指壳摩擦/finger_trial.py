"""Cross pad friction and distal-shell friction with the palm held at low friction."""
import argparse

from common import here, np, torch
from finger_groups import shape_groups
from pad_ppo_transfer import Transfer
from spawn_fixture import FreeStart
from surface_bus import run


class FingerTrial(FreeStart):
    def __init__(self, args):
        super().__init__(args)
        self.materials = [(.1, pad, shell) for shell in (.8, .1) for pad in (.8, .1)]
        self.indices = [self.indices[1]] * 4
        self.arms = [(3, 'scan')] * 4
        self.names = ['pad%d_shell%d' % (round(pad * 10), round(shell * 10)) for _, pad, shell in self.materials]
        self.video_name = self.names[0]
        args.fixture_xyz_mm = [self.placements[i]['shift_mm'] for i in self.indices]
        assert args.fixture_xyz_mm == [[-.6, 6.6, 5.1]] * 4
        args.coefficients = self.materials

    def configure(self, sim, layout):
        Transfer.configure(self, sim, layout)
        for coefficients, ids in zip(self.materials, layout):
            for lane in ids:
                env = sim.envs[lane]
                actor = sim.gym.find_actor_handle(env, 'gmh15')
                groups = shape_groups(sim.pad_body_names, sim.gym.get_actor_rigid_body_shape_indices(env, actor))
                props = sim.gym.get_actor_rigid_shape_properties(env, actor)
                expected = np.full(len(props), .8)
                for selected, value in zip(groups, coefficients):
                    expected[list(selected)] = value
                np.testing.assert_allclose([p.friction for p in props], expected, atol=1e-5)
                cube = sim.gym.find_actor_handle(env, 'cube')
                assert all(abs(p.friction - .8) < 1e-5 for p in sim.gym.get_actor_rigid_shape_properties(env, cube))
        self.shape_counts = [len(g) for g in groups]
        live = torch.ones(layout.size, dtype=torch.bool, device=sim.motor_targets.device)
        self.first_drop = torch.full_like(live, -1, dtype=torch.long)
        original = sim.post_physics_step
        tick = 0

        def record():
            nonlocal tick
            original()
            tick += 1
            drop = sim.extras['drop'].bool()
            self.first_drop[live & drop] = tick
            live.logical_and_(~(sim.reset_buf.bool() | drop | sim.extras['invalid'].bool()))

        sim.post_physics_step = record

    def controller(self, params, device, weights, layout, entry):
        return Transfer.controller(self, params, device, weights, layout, entry)

    def summarize(self, result):
        super().summarize(result)
        result.update(shape_counts=self.shape_counts, material_write='before_prepare_sim')
        for ids, row, coefficients in zip(self.layout, result['rows'], self.materials):
            end = self.first_drop[ids].cpu().numpy()
            np.testing.assert_array_equal(end > 0, row['drops'])
            row.update(palm_mu=coefficients[0], pad_mu=coefficients[1], shell_mu=coefficients[2],
                       cube_mu=.8, first_drop_tick=end.tolist())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    a.mode = 'validate'
    a.radius_mm = .5
    a.setter = 'spawn'
    assert (here / 'run/fusion_surface19_coupon_before_prepare_verified.json').is_file()
    run(a, experiment=FingerTrial(a))
