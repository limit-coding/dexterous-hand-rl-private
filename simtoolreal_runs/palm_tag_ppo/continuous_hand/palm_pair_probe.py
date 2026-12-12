"""Positive control for the palm/cube filter: release a cube onto the back half of the palm."""
import json
from common import here, np, spin_sim, torch
from isaacgym import gymtorch
from palm_contact_test import CONDITIONS, configure


@torch.no_grad()
def run():
    seed = 672401
    rng = np.random.default_rng(seed)
    n = 8
    layout = rng.permutation(n*3).reshape(3, n)
    torch.manual_seed(seed)
    sim = spin_sim(n*3, 110)
    configure(sim, layout)
    device = sim.root_states.device
    ids = torch.arange(n*3, device=device)
    sim.reset_idx(ids)
    start = np.array([0., .025, .32]) + rng.uniform(-.0005, .0005, (n,3))
    sim.root_states[torch.as_tensor(layout, device=device),1,:3] = torch.as_tensor(start, dtype=torch.float32, device=device)
    ci = (2*ids+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(ci),len(ci))
    sim.compute_observations()
    heights = [sim.root_states[:,1,2].cpu().numpy().copy()]
    action = torch.zeros((len(ids),7),device=device)
    for _ in range(30):
        # Out-of-grasp positions are intentional in this fixture test. Keep recording the same falling cube.
        sim.reset_buf.zero_()
        sim.step(action)
        heights.append(sim.root_states[:,1,2].cpu().numpy().copy())
    heights = np.asarray(heights)[:,layout]
    assert np.allclose(heights[0], start[:,2][None], atol=1e-6)
    record = dict(seed=seed, offsets=start.tolist(), dt=.02, conditions=list(CONDITIONS),
                  heights_m=heights.tolist(), min_heights_m=heights.min(0).tolist())
    (here/'run/palm_pair_positive5.json').write_text(json.dumps(record))
    print('minimum heights, median of eight', np.median(heights.min(0),axis=1),flush=True)


if __name__ == '__main__':
    run()
