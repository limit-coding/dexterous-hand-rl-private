"""Measure cube motion with the reset hand target held fixed versus the original fusion controller."""
import argparse
import json
from common import Hand, here, np, spin_sim, torch
from isaacgym import gymtorch
from tactile_handoff import TactileHandoff


@torch.no_grad()
def run(seed, n, out):
    rng = np.random.default_rng(seed)
    offsets_unit = rng.uniform(-1., 1., (n, 3))
    arms = [(radius, mode) for radius in (.5, 3.) for mode in ('hold', 'fusion')]
    layout = rng.permutation(len(arms)*n).reshape(len(arms), n)
    torch.manual_seed(seed)
    sim = spin_sim(layout.size, 160)
    device = sim.root_states.device
    ids = torch.arange(layout.size, device=device)
    idx = torch.as_tensor(layout, device=device)
    sim.reset_idx(ids)
    for (radius, _), order in zip(arms, idx):
        sim.root_states[order, 1, :3] = sim.cube_position + torch.as_tensor(offsets_unit*radius*.001, dtype=torch.float32, device=device)
    cube = (2*ids+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim, gymtorch.unwrap_tensor(sim.root_states), gymtorch.unwrap_tensor(cube), len(ids))
    sim.compute_observations()
    params = json.loads((here/'run/rhythm_a7.json').read_text())[0]['params']
    ctrl = TactileHandoff(np.tile(params, (len(ids), 1)), device, .25, 1.5)
    held = idx[::2].flatten()
    hand = Hand(sim)
    poses = [sim.root_states[:,1,:7].cpu().numpy().copy()]
    joints = [sim.dof_states[:,sim.canonical_indices,0].cpu().numpy().copy()]
    initial_motor = sim.motor_targets[held].clone()
    initial_joints = sim.targets[held].clone()
    live = torch.ones_like(ids, dtype=torch.bool)
    first_drop = torch.full_like(ids, -1)
    first_invalid = first_drop.clone()
    for t in range(150):
        action = ctrl(hand.read())
        action[held] = 0.
        _,_,done,info = sim.step(action)
        assert torch.equal(initial_motor, sim.motor_targets[held]) and torch.equal(initial_joints, sim.targets[held])
        first_drop[live & info['drop'].bool()] = t+1
        first_invalid[live & info['invalid'].bool()] = t+1
        live &= ~(done.bool() | info['invalid'].bool())
        poses.append(sim.root_states[:,1,:7].cpu().numpy().copy())
        joints.append(sim.dof_states[:,sim.canonical_indices,0].cpu().numpy().copy())
    path = here/'run'/out
    np.savez_compressed(path.with_suffix('.npz'), pose=poses, joints=joints, layout=layout, offsets_unit=offsets_unit,
                        first_drop=first_drop.cpu().numpy(), first_invalid=first_invalid.cpu().numpy())
    path.with_suffix('.json').write_text(json.dumps(dict(seed=seed, n=n, arms=arms, dt=.02, seconds=3.)))
    print('complete', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--n', type=int, required=True)
    parser.add_argument('--out', required=True)
    opts = parser.parse_args()
    run(opts.seed, opts.n, opts.out)
