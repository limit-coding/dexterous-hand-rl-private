"""Repeat identical starts with one frozen fusion controller in shuffled simulator lanes."""
import argparse
import json
from common import Hand, here, np, spin_sim, torch
from isaacgym import gymtorch
from grip_entry import FEATURES, hand_features
from tactile_handoff import TactileHandoff


@torch.no_grad()
def run(seed, n, out):
    root = here / 'run'
    rng = np.random.default_rng(seed)
    offsets = rng.uniform(-.003, .003, (n, 3))
    layout = rng.permutation(4*n).reshape(4, n)
    torch.manual_seed(seed)
    sim = spin_sim(4*n, 610)
    device = sim.root_states.device
    ids = torch.arange(4*n, device=device)
    idx = torch.as_tensor(layout, device=device)
    sim.reset_idx(ids)
    sim.root_states[idx, 1, :3] = sim.cube_position + torch.as_tensor(offsets, dtype=sim.root_states.dtype, device=device)
    cube = (2*ids+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim, gymtorch.unwrap_tensor(sim.root_states),
                                                gymtorch.unwrap_tensor(cube), len(ids))
    sim.compute_observations()
    for initial in (sim.root_states[:, 1], sim.dof_states, sim.motor_targets):
        ordered = initial[idx]
        assert torch.equal(ordered, ordered[:1].expand_as(ordered))
    params = json.loads((root/'rhythm_a7.json').read_text())[0]['params']
    ctrl = TactileHandoff(np.tile(params, (4*n, 1)), device, .25, 1.5)
    hand = Hand(sim)
    live = torch.ones_like(ids, dtype=torch.bool)
    drop = torch.zeros_like(live)
    inputs, delta = [], []
    for t in range(600):
        h = hand.read()
        if t <= 50 and t % 5 == 0:
            inputs.append(hand_features(h)[idx].cpu().numpy().copy())
        _, _, done, info = sim.step(ctrl(h))
        delta.append(torch.where(live, info['rotation_toward_goal'], 0.).cpu().numpy().copy())
        drop |= live & info['drop'].bool()
        live &= ~(done.bool() | info['invalid'].bool())
    cum = np.vstack((np.zeros(4*n), np.cumsum(delta, axis=0, dtype=float)))
    min2 = np.rad2deg(cum[100:] - cum[:-100]).min(0)
    passed = (live.cpu().numpy() & (cum[-1] >= 1.2*2*np.pi) & (min2 >= 15))[layout]
    np.savez_compressed(root/(out+'.npz'), offsets=offsets, layout=layout, hand=inputs,
                        passed=passed, min2=min2[layout], drops=drop.cpu().numpy()[layout])
    hand_at = np.asarray(inputs)[:, :, :, FEATURES.index('thumb_minus_ring_N')]
    def mismatches(decisions):
        return [int(np.sum(decisions[i] != decisions[j])) for i in range(4) for j in range(i+1,4)]
    result = dict(seed=seed, n=n, radius_mm=3, seconds=12, features=FEATURES,
                  passes=passed.sum(1).tolist(), pass_disagreements=mismatches(passed),
                  sign_disagreements_at_1s=mismatches(hand_at[-1]<=0),
                  mean_sign_disagreements_08_to_1s=mismatches(hand_at[-3:].mean(0)<=0))
    (root/(out+'.json')).write_text(json.dumps(result))
    print(result, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    run(args.seed, args.n, args.out)
