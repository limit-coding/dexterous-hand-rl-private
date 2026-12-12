"""Randomized one-time amplitude pulse following a frozen encoder and tactile alarm."""
import argparse
from collections import deque
import json

from common import Hand, here, np, score, spin_sim, torch
from fit_steady_stall import hand_features
from isaacgym import gymtorch
from paired_handoff import verify_full_trace
from scipy.special import expit
from train_grasp_transition import GraspTransition


@torch.no_grad()
def run(args):
    root = here / 'run'
    spec = json.loads((root / args.detector).read_text())
    assert args.seed not in (spec['train_seed'], spec['test_seed'])
    model = spec['model']
    start_rng, treatment_rng = [np.random.default_rng(v) for v in np.random.SeedSequence(args.seed).spawn(2)]
    offsets = start_rng.uniform(-.003, .003, (args.n, 3))
    treatment = treatment_rng.permutation(args.n) % 2 == 0
    torch.manual_seed(args.seed)
    sim = spin_sim(args.n, 3010)
    device = sim.root_states.device
    ids = torch.arange(args.n, device=device)
    sim.reset_idx(ids)
    sim.root_states[:, 1, :3] = sim.cube_position + torch.as_tensor(offsets, device=device, dtype=torch.float32)
    actors = (ids * 2 + 1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim, gymtorch.unwrap_tensor(sim.root_states),
                                               gymtorch.unwrap_tensor(actors), args.n)
    sim.compute_observations()
    library = json.loads((root / 'entry_library8.json').read_text())
    weights = library['weights'][library['names'].index('sixth')]
    params = json.loads((root / 'rhythm_a7.json').read_text())[0]['params']
    ctrl = GraspTransition(np.tile(params, (args.n, 1)), device, np.tile(weights, (args.n, 1)))
    hand = Hand(sim)
    hand_frames = deque(maxlen=20)
    alarm_tick = np.full(args.n, -1, int)
    treatment_mask = torch.as_tensor(treatment, device=device)
    clock = torch.full_like(ids, -1000)
    run_length = np.zeros(args.n, int)
    delta = np.empty((3000, args.n), np.float32)
    poses = np.empty((3000, args.n, 7), np.float32)
    first_drop = torch.full_like(ids, -1)
    first_end = first_drop.clone()
    invalid = torch.zeros_like(ids, dtype=torch.bool)
    for t in range(3000):
        live = first_end < 0
        h = hand.read()
        if t % 5 == 0:
            hand_frames.append(h[:, -1].cpu().numpy())
        if 250 <= t <= 2600 and t % 10 == 0:
            x = hand_features(np.stack(hand_frames))
            z = np.clip((x - model['mean']) / model['scale'], -5., 5.)
            p = expit(np.einsum('ij,j->i', z, model['coef']) + model['bias'])
            run_length = np.where(p > model['threshold'], run_length + 1, 0)
            new = (run_length >= 3) & (alarm_tick < 0) & live.cpu().numpy()
            alarm_tick[new] = t
            clock[torch.as_tensor(new, device=device)] = t
        # A smooth, bounded increase over two seconds, zero at both ends.
        age = ((t - clock) / 100.).clamp(0., 1.)
        bump = torch.where((t - clock < 100) & treatment_mask, torch.sin(age * np.pi).square(), 0.)
        ctrl.p[:, 1] = params[1] * (1. + .10 * bump)
        act = torch.zeros((args.n, 7), device=device) if t < 30 else ctrl(h)
        _, _, done, info = sim.step(act)
        first_drop[live & info['drop'].bool()] = t + 1
        invalid |= live & info['invalid'].bool()
        delta[t] = torch.where(live, info['rotation_toward_goal'], 0.).cpu().numpy()
        first_end[live & (done.bool() | info['invalid'].bool())] = t + 1
        poses[t] = sim.root_states[:, 1, :7].cpu().numpy()
        if (t + 1) % 500 == 0:
            print('steps, triggered', t + 1, int((alarm_tick >= 0).sum()), flush=True)
    end = first_end.cpu().numpy()
    drop = first_drop.cpu().numpy()
    metrics = score(delta, drop >= 0, invalid.cpu().numpy(), end < 0)
    for start in range(0, args.n, 96):
        sl = slice(start, start + 96)
        verify_full_trace(poses[:, sl], sim.cube_position.cpu().numpy(),
                          {key: np.asarray(value)[sl] for key, value in metrics.items()})
    np.savez_compressed(root / (args.out + '_trace.npz'), pose=poses, delta=delta, offsets=offsets)
    result = dict(seed=args.seed, n=args.n, detector=args.detector, treatment=treatment.tolist(),
                  alarm_tick=alarm_tick.tolist(), first_end=end.tolist(), first_drop=drop.tolist(), **metrics)
    (root / (args.out + '.json')).write_text(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--detector', required=True)
    parser.add_argument('--n', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', required=True)
    run(parser.parse_args())
