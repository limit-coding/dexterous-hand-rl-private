"""Select the opening phase from a single hand reading at 1 s; all arms keep encoder/touch feedback."""
import argparse
import json
from common import Hand, here, np, score, spin_sim, torch
from isaacgym import gymtorch
from opening_handoff import OpeningHandoff
from paired_handoff import verify_full_trace
from tactile_handoff import TactileHandoff

FEATURES = ('thumb_force_N', 'ring_force_N', 'thumb_minus_ring_N', 'ring_tracking_error', 'thumb_tracking_error')
PHASES = (0., .18, .09, -.09)


def hand_features(history):
    latest = history[:, -1]
    force = latest[:, -5:].expm1()
    error = (latest[:, 7:14] - latest[:, :7]) * .5
    return torch.stack((force[:, 0], force[:, 3], force[:, 0] - force[:, 3], error[:, 2], error[:, 5]), 1)


def fit_gate(features, passed):
    # A single split between a fixed phase and the original motion. The next seed evaluates it online.
    base = passed[0]
    candidates = []
    for column, name in enumerate(FEATURES):
        values = features[:, column]
        for threshold in np.unique(np.quantile(values, [.25, .5, .75])):
            for below in (True, False):
                switch = values <= threshold if below else values > threshold
                if min(switch.sum(), (~switch).sum()) < len(values) * .2:
                    continue
                for arm, phase in enumerate(PHASES[1:], 1):
                    result = np.where(switch, passed[arm], base)
                    candidates.append(dict(feature=name, threshold=float(threshold), below=below, phase=phase,
                                           training_passes=int(result.sum()), training_switches=int(switch.sum())))
    return max(candidates, key=lambda row: row['training_passes'])


@torch.no_grad()
def run(args):
    root = here / 'run'
    rule = json.loads((root / args.rule).read_text())['rule'] if args.rule else None
    phases = [0., rule['phase'], 0.] if rule else list(PHASES)
    n = args.n
    total = len(phases) * n
    rng = np.random.default_rng(args.seed)
    offsets = rng.uniform(-args.radius_mm, args.radius_mm, (n, 3)) / 1000.
    # Randomize arm and trial placement in the physics batch, preserving matched starts.
    layout = rng.permutation(total).reshape(len(phases), n)
    torch.manual_seed(args.seed)
    sim = spin_sim(total, args.steps + 10)
    device = sim.root_states.device
    idx = torch.as_tensor(layout, device=device)
    ids = torch.arange(total, device=device)
    sim.reset_idx(ids)
    sim.root_states[idx, 1, :3] = sim.cube_position + torch.as_tensor(offsets, dtype=sim.root_states.dtype, device=device)[None]
    cube_ids = (ids * 2 + 1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim, gymtorch.unwrap_tensor(sim.root_states),
                                                gymtorch.unwrap_tensor(cube_ids), total)
    sim.compute_observations()
    params = np.tile(json.loads((root / 'rhythm_a7.json').read_text())[0]['params'], (n, 1))
    assert params[0, 7] > 1., 'the hand reading must precede the start of the gait'
    models = [TactileHandoff(params, device, .25, 1.5)]
    for phase in phases[1:]:
        models.append(OpeningHandoff(params, device, 0., torch.full((n,), phase, device=device)))
    hand = Hand(sim)
    live = torch.ones_like(ids, dtype=torch.bool)
    drops = torch.zeros_like(live)
    invalid = torch.zeros_like(live)
    delta, poses, video_joints, video_forces = [], [], [], []
    for t in range(args.steps):
        obs = hand.read()
        if t == 50:
            features = hand_features(obs)[idx]
            if rule:
                v = features[-1, :, FEATURES.index(rule['feature'])]
                switch = (v <= rule['threshold']) if rule['below'] else (v > rule['threshold'])
                models[-1].entry_phase = torch.where(switch, rule['phase'], 0.)
        actions = torch.empty((total, 7), device=device)
        for group, model in enumerate(models):
            actions[idx[group]] = model(obs[idx[group]])
        _, _, done, info = sim.step(actions)
        delta.append(torch.where(live, info['rotation_toward_goal'], 0.).cpu().numpy().copy())
        drops |= live & info['drop'].bool()
        invalid |= live & info['invalid'].bool()
        live &= ~(done.bool() | info['invalid'].bool())
        if args.steps == 3000:
            poses.append(sim.root_states[:, 1, :7].cpu().numpy().copy())
            if t % 4 == 0:
                video_joints.append(sim.dof_states[:, sim.canonical_indices, 0].cpu().numpy().copy())
                video_forces.append(sim.contact_forces[:, sim.tip_indices].norm(dim=-1).cpu().numpy().copy())
        if (t+1) % 500 == 0:
            print('steps', t+1, flush=True)
    progress = np.asarray(delta)
    drops_np = drops.cpu().numpy()
    if poses:
        scores = score(progress, drops_np, invalid.cpu().numpy(), live.cpu().numpy())
        pose = np.asarray(poses)
        verify_full_trace(pose, sim.cube_position.cpu().numpy(), scores)
        np.savez_compressed(root / (args.out + '_trace.npz'), pose=pose, offsets=offsets, layout=layout,
                            video_steps=np.arange(0, args.steps, 4), joints=video_joints, forces=video_forces)
        passed = np.asarray(scores['passed'])
    else:
        cum = np.vstack((np.zeros(total), np.cumsum(progress, axis=0, dtype=float)))
        windows = np.rad2deg(cum[100:] - cum[:-100])
        passed = live.cpu().numpy() & (windows.min(0) >= 15) & (cum[-1] / (2*np.pi) >= args.steps * .002)
    observed = features.cpu().numpy()
    if not rule:
        rule = fit_gate(observed[0], passed[layout])
    rows = []
    for arm, order in enumerate(layout):
        row = dict(passed=passed[order].tolist(), drops=drops_np[order].tolist())
        if poses:
            row.update({k: np.asarray(v)[order].tolist() for k, v in scores.items()})
        rows.append(row)
    result = dict(seed=args.seed, radius_mm=args.radius_mm, seconds=args.steps*.02, input_rule=args.rule,
                  phases=phases, rule=rule, features=list(FEATURES), hand_at_1s=observed.tolist(), rows=rows)
    if args.rule:
        result['switched'] = switch.cpu().tolist()
    (root / (args.out + '.json')).write_text(json.dumps(result, allow_nan=False))
    print('passes', [sum(r['passed']) for r in rows], 'rule', rule, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--radius-mm', type=float, required=True)
    p.add_argument('--steps', type=int, choices=[600, 3000], required=True)
    p.add_argument('--rule')
    p.add_argument('--out', required=True)
    run(p.parse_args())
