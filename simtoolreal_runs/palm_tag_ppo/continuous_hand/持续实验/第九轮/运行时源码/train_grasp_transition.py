"""Fit the 0–3.2 s transition with bounded motor target offsets using cross-entropy search."""
import argparse
import json
from common import Hand, here, np, score, spin_sim, torch
from isaacgym import gymtorch
from paired_handoff import verify_full_trace
from tactile_handoff import TactileHandoff

LIMIT = .10
HOLDS = (0, 30)


class GraspTransition(TactileHandoff):
    def __init__(self, params, device, weights):
        super().__init__(params, device, .25, 1.5)
        self.w = torch.as_tensor(weights, device=device, dtype=torch.float32)

    def reference(self, history):
        t = self.t * .02
        ref = super().reference(history)
        if 0. < t < 3.2:
            first = np.sin(np.pi*t/1.5)**2 if t < 1.5 else 0.
            second = np.sin(np.pi*(t-1.)/2.2)**2 if t > 1. else 0.
            residual = first*self.w[:, :3] + second*self.w[:, 3:6]
            # Three 10 Hz frames of contact and the latest seven encoder readings.
            forces = history[:, [0,1,3], -5:].expm1().mean(1)[:, [3,0]]
            error = (history[:, -1, [9,12]] - history[:, -1, [2,5]])*.5
            gate = (1. - error.abs()/.09).clamp(0.,1.)
            residual[:, 1:] += max(first,second)*self.w[:,6:]*(1.-forces/2.).clamp(-1.,1.)*gate
            ref[:, [1,2,5]] = (ref[:, [1,2,5]] + residual.clamp(-LIMIT,LIMIT)).clamp(0.,1.)
        return ref


def population(args, rng, root):
    anchors = [np.zeros(8)]
    if args.anchor:
        anchor = json.loads((root/args.anchor).read_text())['weights']
        anchors.append(np.asarray(anchor))
    if args.previous:
        prior = json.loads((root/args.previous).read_text())
        elite = np.asarray([r['weights'] for r in prior['ranking'][:5]])
        if args.finalists:
            challengers = [r['weights'] for r in prior['ranking']
                           if not any(np.array_equal(r['weights'], a) for a in anchors)]
            return np.unique(np.vstack((anchors, challengers[:args.finalists])), axis=0)
        center = elite.mean(0)
        scale = np.maximum(elite.std(0), .018)
        if not any(np.array_equal(elite[0], a) for a in anchors):
            anchors.append(elite[0])
    else:
        center = anchors[-1]
        scale = np.full(8, .035 if args.anchor else .045)
    draws = rng.normal(center, scale, (args.population-len(anchors),8))
    return np.vstack((anchors,np.clip(draws,-LIMIT,LIMIT)))


@torch.no_grad()
def run(args):
    root = here/'run'
    rng = np.random.default_rng(args.seed)
    candidates = population(args,rng,root)
    n, count = args.n, len(candidates)
    offsets = rng.uniform(-args.radius_mm,args.radius_mm,(n,3))/1000
    total = len(HOLDS)*count*n
    layout = rng.permutation(total).reshape(len(HOLDS), count, n)
    torch.manual_seed(args.seed)
    sim = spin_sim(total,args.steps+10)
    device = sim.root_states.device
    idx = torch.as_tensor(layout,device=device)
    ids = torch.arange(total,device=device)
    sim.reset_idx(ids)
    sim.root_states[idx,1,:3] = sim.cube_position + torch.as_tensor(offsets,dtype=torch.float32,device=device)
    if args.orientation_deg:
        rotation_axes = rng.normal(size=(n,3))
        rotation_axes /= np.linalg.norm(rotation_axes,axis=1,keepdims=True)
        half_angle = np.deg2rad(rng.uniform(-args.orientation_deg,args.orientation_deg,n))*.5
        quats = np.column_stack((rotation_axes*np.sin(half_angle)[:,None],np.cos(half_angle)))
        sim.root_states[idx,1,3:7] = torch.as_tensor(quats,dtype=sim.root_states.dtype,device=device)
        sim.prev_cube_quat[:] = sim.root_states[:,1,3:7]
    initial_quats = sim.root_states[:,1,3:7].cpu().numpy().copy()
    cube_ids = (2*ids+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(cube_ids),total)
    sim.compute_observations()
    params = np.tile(json.loads((root/'rhythm_a7.json').read_text())[0]['params'],(count*n,1))
    models = [GraspTransition(params,device,np.repeat(candidates,n,axis=0)) for _ in HOLDS]
    arm_ids = [i.flatten() for i in idx]
    hand = Hand(sim)
    live = torch.ones_like(ids,dtype=torch.bool)
    drops = torch.zeros_like(live)
    invalid = torch.zeros_like(live)
    deltas, poses = [], []
    for t in range(args.steps):
        obs = hand.read()
        action = torch.zeros((total,7),device=device)
        for wait,order,model in zip(HOLDS,arm_ids,models):
            if t >= wait:
                action[order] = model(obs[order])
        _,_,done,info = sim.step(action)
        deltas.append(torch.where(live,info['rotation_toward_goal'],0.).cpu().numpy().copy())
        drops |= live & info['drop'].bool()
        invalid |= live & info['invalid'].bool()
        live &= ~(done.bool() | info['invalid'].bool())
        if args.steps == 3000:
            poses.append(sim.root_states[:,1,:7].cpu().numpy().copy())
        if (t+1)%300 == 0:
            print('simulation steps',t+1,flush=True)
    delta = np.asarray(deltas)
    if poses:
        pose = np.asarray(poses)
        metrics = score(delta,drops.cpu().numpy(),invalid.cpu().numpy(),live.cpu().numpy())
        verify_full_trace(pose,sim.cube_position.cpu().numpy(),metrics,initial_quats)
        np.savez_compressed(root/(args.out+'_trace.npz'),pose=pose,layout=layout,offsets=offsets,initial_quats=initial_quats)
    else:
        cum = np.vstack((np.zeros(total),delta.cumsum(0,dtype=float)))
        min2 = np.rad2deg(cum[100:]-cum[:-100]).min(0)
        turns = cum[-1]/(2*np.pi)
        passed = live.cpu().numpy() & (min2 >= 15) & (turns >= args.steps*.002)
        metrics = dict(passed=passed,drops=drops.cpu().numpy(),min2=min2,turns=turns)
    passed = np.asarray(metrics['passed'])
    partial = np.clip((np.asarray(metrics['min2'])+15.)/60.,0.,1.)
    reward = .8*passed+.2*partial*live.cpu().numpy()
    ranking = []
    for i,w in enumerate(candidates):
        ids_i = layout[:,i]
        means = reward[ids_i].mean(axis=1)
        rows = [{k:np.asarray(v)[order].tolist() for k,v in metrics.items()} for order in ids_i]
        ranking.append(dict(weights=w.tolist(),objective=float(.5*means.mean()+.5*means.min()),rows=rows,lane_group=i))
    ranking.sort(key=lambda item:item['objective'],reverse=True)
    record = dict(seed=args.seed,n=n,steps=args.steps,radius_mm=args.radius_mm,holds_ticks=HOLDS,
                  previous=args.previous,anchor=args.anchor,orientation_deg=args.orientation_deg,ranking=ranking)
    (root/(args.out+'.json')).write_text(json.dumps(record,allow_nan=False))
    baseline = next(r for r in ranking if not any(r['weights']))
    print('passes [immediate, settled]: baseline / best',
          [[sum(a['passed']) for a in r['rows']] for r in (baseline,ranking[0])],flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--population',type=int,default=24)
    p.add_argument('--steps',type=int,choices=[300,600,3000],required=True)
    p.add_argument('--radius-mm',type=float,default=3.)
    p.add_argument('--orientation-deg',type=float,default=0.)
    p.add_argument('--previous')
    p.add_argument('--anchor')
    p.add_argument('--finalists',type=int)
    p.add_argument('--out',required=True)
    run(p.parse_args())
