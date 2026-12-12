"""Test frozen hand policies during a short communication fault around the start of motion."""
import argparse
import json
from common import Hand, here, np, score, spin_sim, torch
from isaacgym import gymtorch
from paired_handoff import verify_full_trace
from train_grasp_transition import GraspTransition

CONDITIONS = ('clean', 'tactile_hold_500ms', 'encoder_delay_40ms')
HOLD = 30


@torch.no_grad()
def run(args):
    root = here/'run'
    rng = np.random.default_rng(args.seed)
    n = args.n
    offsets = rng.uniform(-args.radius_mm, args.radius_mm, (n,3))/1000.
    onset = HOLD + 5*rng.integers(2,9,n)
    layout = rng.permutation(2*len(CONDITIONS)*n).reshape(2,len(CONDITIONS),n)
    total = layout.size
    torch.manual_seed(args.seed)
    sim = spin_sim(total,3010)
    device = sim.root_states.device
    ids = torch.arange(total,device=device)
    idx = torch.as_tensor(layout,device=device)
    start = torch.empty_like(ids)
    start[idx] = torch.as_tensor(onset,device=device)
    touch_fault = torch.zeros_like(ids,dtype=torch.bool)
    encoder_fault = torch.zeros_like(touch_fault)
    touch_fault[idx[:,1]] = True
    encoder_fault[idx[:,2]] = True
    weights = torch.zeros((total,8),device=device)
    frozen = json.loads((root/args.anchor).read_text())['weights']
    weights[idx[1]] = torch.as_tensor(frozen,device=device)
    sim.reset_idx(ids)
    sim.root_states[idx,1,:3] = sim.cube_position + torch.as_tensor(offsets,dtype=sim.root_states.dtype,device=device)
    cube_ids=(2*ids+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(cube_ids),total)
    sim.compute_observations()
    params = np.tile(json.loads((root/'rhythm_a7.json').read_text())[0]['params'], (total,1))
    ctrl = GraspTransition(params,device,weights.cpu().numpy())
    hand = Hand(sim)
    live = torch.ones_like(ids,dtype=torch.bool)
    drops = torch.zeros_like(live)
    invalid = torch.zeros_like(live)
    deltas, poses, raw_frames, delivered_frames = [], [], [], []
    for t in range(3000):
        raw = hand.read()
        latest = raw[:,-1].clone()
        if t == 0:
            hist = latest[:,None].expand(-1,11,-1).clone()
        during = (t >= start) & (t < start+25)
        latch = during & touch_fault
        latest[latch,-5:] = hist[latch,-1,-5:]
        delay = during & encoder_fault
        latest[delay,:7] = raw[delay,2,:7]
        hist = torch.cat((hist[:,1:],latest[:,None]),1)
        sent = hist[:,[0,5,8,10]]
        if t < 110:
            raw_frames.append(raw[:,-1].cpu().numpy().copy())
            delivered_frames.append(latest.cpu().numpy().copy())
        action = torch.zeros((total,7),device=device) if t < HOLD else ctrl(sent)
        _,_,done,info = sim.step(action)
        deltas.append(torch.where(live,info['rotation_toward_goal'],0.).cpu().numpy().copy())
        drops |= live & info['drop'].bool()
        invalid |= live & info['invalid'].bool()
        live &= ~(done.bool() | info['invalid'].bool())
        poses.append(sim.root_states[:,1,:7].cpu().numpy().copy())
        if (t+1)%500==0:
            print('simulation steps',t+1,flush=True)
    raw_frames, delivered_frames = np.asarray(raw_frames), np.asarray(delivered_frames)
    for arm in layout:
        for cond, order in enumerate(arm):
            expected = raw_frames[:,order].copy()
            for j, first in enumerate(onset):
                if cond == 1:
                    expected[first:first+25,j,-5:] = expected[first-1,j,-5:]
                if cond == 2:
                    expected[first:first+25,j,:7] = raw_frames[first-2:first+23,order[j],:7]
            np.testing.assert_array_equal(expected, delivered_frames[:,order])
    pose = np.asarray(poses)
    stats = score(np.asarray(deltas),drops.cpu().numpy(),invalid.cpu().numpy(),live.cpu().numpy())
    verify_full_trace(pose,sim.cube_position.cpu().numpy(),stats)
    np.savez_compressed(root/(args.out+'_trace.npz'),pose=pose,layout=layout,offsets=offsets,
                        onset=onset,raw_hand=raw_frames,delivered_hand=delivered_frames)
    rows = []
    for policy,arm in zip(('original','transition5'),layout):
        for cond,order in zip(CONDITIONS,arm):
            rows.append(dict(policy=policy,condition=cond,**{k:np.asarray(v)[order].tolist() for k,v in stats.items()}))
    record = dict(seed=args.seed, n=n, radius_mm=args.radius_mm, seconds=60, hold_s=.6,
                  onset_steps=onset.tolist(), weights=frozen, rows=rows)
    (root/(args.out+'.json')).write_text(json.dumps(record,allow_nan=False))
    print([(r['policy'],r['condition'],sum(r['passed']),sum(r['drops'])) for r in rows],flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--radius-mm',type=float,required=True)
    p.add_argument('--anchor',required=True)
    p.add_argument('--out',required=True)
    run(p.parse_args())
