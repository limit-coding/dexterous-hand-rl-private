"""Test the current driver contact-lead rule on the fused policy in simulation."""
import argparse
import json

from common import here, np, torch
from cube_dynamics import set_cube_dynamics
from isaacgym import gymtorch
from matched_handoff import compare
from motor_slew import CountLimiter, interp
from train_grasp_transition import GraspTransition


def run(args):
    root = here / 'run'
    cal = json.loads((root / 'motor_counts11.json').read_text())
    estimate = json.loads((root / 'printed_cube_inertia.json').read_text())
    weights = json.loads((root / 'entry_library8.json').read_text())['weights'][1]
    names = ['speed_only', 'speed_and_thumb_cmc_lead', 'speed_and_all_leads']
    state = {}

    def configure(sim, layout):
        assert sim.control == 'measured7' and sim.action_mode != 'residual'
        assert abs(sim.cfg['env']['actionDelta'] - .025) < 1.e-7
        device = sim.root_states.device
        mass = estimate['slicer_mass_g'] * .001
        inertia = mass * .054**2 / 6 * np.asarray(estimate['diag_ratios_to_uniform'])
        set_cube_dynamics(sim, [layout.ravel()], [mass], [inertia])
        guard = torch.zeros((layout.size, 7), device=device, dtype=torch.bool)
        guard[layout[1], 4] = True
        guard[layout[2]] = True
        tables = [torch.tensor(table, device=device, dtype=torch.float32).T.contiguous()
                  for table in cal['tables']]
        state['peak'] = torch.zeros_like(guard, dtype=torch.float32)
        state['changed'] = torch.zeros_like(guard, dtype=torch.long)
        original = sim.pre_physics_step

        def guarded_step(*step_args, **kwargs):
            # The simulator may reset a lane within its pre-step after its first failure.
            reset = sim.reset_buf.bool().clone()
            original(*step_args, **kwargs)
            targets = sim.motor_targets.clone()
            for j, table in enumerate(tables):
                observed = interp(state['encoder'][:, j], table)
                candidate = interp(targets[:, j], table)
                gap = candidate - observed
                change = guard[:, j] & ~reset & (gap.abs() > 1500)
                bounded = observed + gap.clamp(-1500, 1500)
                targets[:, j] = torch.where(change, interp(bounded, table, inverse=True), targets[:, j])
                final_gap = (interp(targets[:, j], table) - observed).abs()
                state['peak'][:, j] = torch.maximum(state['peak'][:, j],
                                                    torch.where(~reset, final_gap, 0.))
                state['changed'][:, j] += change
            sim.motor_targets.copy_(targets)
            sim.targets[:] = sim.closure_to_joints(sim.motor_targets)
            sim.gym.set_dof_position_target_tensor(sim.sim, gymtorch.unwrap_tensor(sim.targets))

        sim.pre_physics_step = guarded_step

    def make_policy(params, device, layout):
        ctrl = GraspTransition(params, device, np.tile(weights, (len(params), 1)))
        limiter = CountLimiter(cal, np.full(len(params), 8000.), device)
        tick = 0

        def command(obs):
            nonlocal tick
            state['encoder'] = (obs[:, -1, :7] + 1) * .5
            tick += 1
            if tick <= 30:
                return torch.zeros((len(params), 7), device=device)
            return limiter.apply((obs[:, -1, 7:14] + 1) * .5, ctrl(obs))
        return command

    args.steps = 3000
    rows = compare(args, [0] * len(names), configure, make_policy)
    with np.load(root / (args.out + '_trace.npz')) as trace:
        layout = trace['layout']
    for i, (name, row, ids) in enumerate(zip(names, rows, layout)):
        maxima = state['peak'][ids].amax(0).cpu().numpy()
        if i == 1:
            assert maxima[4] <= 1500.03
        if i == 2:
            assert np.all(maxima <= 1500.03)
        row.update(condition=name, hold_ticks=30, max_applied_gap_counts=maxima.tolist(),
                   corrective_steps_including_after_terminal=state['changed'][ids].sum(0).cpu().tolist())
    result = dict(seed=args.seed, n=args.n, radius_mm=args.radius_mm, rows=rows)
    (root / (args.out + '.json')).write_text(json.dumps(result, allow_nan=False))
    print([(r['condition'], sum(r['passed']), sum(r['drops'])) for r in rows], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--radius-mm', type=float, required=True)
    p.add_argument('--out', required=True)
    run(p.parse_args())
