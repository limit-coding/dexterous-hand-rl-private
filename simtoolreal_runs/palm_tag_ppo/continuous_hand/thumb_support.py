"""Test bounded thumb assistance during grasp acquisition with matched physical starts."""
import argparse
import itertools
import json
from common import Hand, here, np, score, spin_sim, torch
from isaacgym import gymtorch
from paired_handoff import verify_full_trace
from tactile_handoff import TactileHandoff


class ThumbSupport(TactileHandoff):
    def __init__(self, params, device, amplitude, force_target):
        super().__init__(params, device, .25, 1.5)
        self.amplitude = amplitude
        self.force_target = force_target

    def reference(self, history):
        t = self.t * .02
        ref = super().reference(history)
        if .55 < t < 1.65:
            # Increase the existing thumb channel 5 command only. Taper the change before steady spinning.
            envelope = min(1., (t - .55) / .2, (1.65 - t) / .35)
            forces = history[:, [0, 1, 3], -5].expm1().mean(1)
            load_gate = (1. - forces / self.force_target.clamp_min(.01)).clamp(0., 1.)
            # A zero target is a fixed-amplitude control arm.
            load_gate = torch.where(self.force_target > 0, load_gate, 1.)
            tracking_error = (history[:, -1, 12] - history[:, -1, 5]) * .5
            tracking_gate = (1. - tracking_error.clamp_min(0.) / .06).clamp(0., 1.)
            correction = envelope * self.amplitude * load_gate * tracking_gate
            ref[:, 5] = (ref[:, 5] + correction).clamp(0., 1.)
        return ref


@torch.no_grad()
def run(args):
    root = here / 'run'
    if args.frozen:
        choice = json.loads((root / args.frozen).read_text())['selected']
        variants = [[0., 0.], [choice[0], 0.], choice]
    else:
        variants = [[0., 0.]] + list(itertools.product([.025, .05], [0., 1., 2.5]))
    rng = np.random.default_rng(args.seed)
    offsets = rng.uniform(-args.radius_mm, args.radius_mm, (args.n, 3)) / 1000.
    total = len(variants) * args.n
    layout = np.roll(rng.permutation(total).reshape(len(variants), args.n), args.rotate, axis=0)
    torch.manual_seed(args.seed)
    sim = spin_sim(total, args.steps + 10)
    device = sim.root_states.device
    ids = torch.arange(total, device=device)
    idx = torch.as_tensor(layout, device=device)
    sim.reset_idx(ids)
    sim.root_states[idx, 1, :3] = sim.cube_position + torch.as_tensor(offsets, dtype=sim.root_states.dtype, device=device)
    cube = (2*ids+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim, gymtorch.unwrap_tensor(sim.root_states), gymtorch.unwrap_tensor(cube), total)
    sim.compute_observations()
    for state in (sim.root_states[:, 1], sim.dof_states, sim.motor_targets):
        assert torch.equal(state[idx], state[idx[:1]].expand_as(state[idx]))
    params = json.loads((root / 'rhythm_a7.json').read_text())[0]['params']
    setting = torch.empty((total, 2), device=device)
    setting[idx] = torch.tensor(variants, device=device)[:, None, :]
    ctrl = ThumbSupport(np.tile(params, (total, 1)), device, setting[:, 0], setting[:, 1])
    hand = Hand(sim)
    live = torch.ones_like(ids, dtype=torch.bool)
    drops = torch.zeros_like(live)
    invalid = torch.zeros_like(live)
    deltas, poses = [], []
    for t in range(args.steps):
        _, _, done, info = sim.step(ctrl(hand.read()))
        drops |= live & info['drop'].bool()
        invalid |= live & info['invalid'].bool()
        deltas.append(torch.where(live, info['rotation_toward_goal'], 0.).cpu().numpy().copy())
        live &= ~(done.bool() | info['invalid'].bool())
        if args.steps == 3000:
            poses.append(sim.root_states[:, 1, :7].cpu().numpy().copy())
        if (t+1) % 500 == 0:
            print('simulation steps', t+1, flush=True)
    progress = np.asarray(deltas)
    if poses:
        scores = score(progress, drops.cpu().numpy(), invalid.cpu().numpy(), live.cpu().numpy())
        pose = np.asarray(poses)
        verify_full_trace(pose, sim.cube_position.cpu().numpy(), scores)
        np.savez_compressed(root / (args.out + '_trace.npz'), pose=pose, layout=layout, offsets=offsets)
    else:
        cum = np.vstack((np.zeros(total), np.cumsum(progress, axis=0, dtype=float)))
        turns = cum[-1] / (2*np.pi)
        min2 = np.rad2deg(cum[100:] - cum[:-100]).min(0)
        passed = live.cpu().numpy() & (min2 >= 15) & (turns >= 1.2)
        scores = dict(passed=passed, min2=min2, turns=turns, drops=drops.cpu().numpy())
    rows = []
    for variant, order in zip(variants, layout):
        metrics = {k: np.asarray(v)[order].tolist() for k, v in scores.items()}
        rows.append(dict(setting=variant, **metrics))
    ranked = max((r for r in rows if r['setting'][1] > 0),
                 key=lambda r: (sum(r['passed']), -sum(r['drops']), np.median(r['min2'])))
    report = dict(seed=args.seed, radius_mm=args.radius_mm, seconds=args.steps*.02, n=args.n, rotate=args.rotate,
                  frozen_from=args.frozen, selected=ranked['setting'], rows=rows)
    (root / (args.out + '.json')).write_text(json.dumps(report, allow_nan=False))
    print([(r['setting'], sum(r['passed']), sum(r['drops'])) for r in rows], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--radius-mm', type=float, required=True)
    p.add_argument('--steps', type=int, choices=[600, 3000], required=True)
    p.add_argument('--rotate', type=int, default=0)
    p.add_argument('--frozen')
    p.add_argument('--out', required=True)
    run(p.parse_args())
