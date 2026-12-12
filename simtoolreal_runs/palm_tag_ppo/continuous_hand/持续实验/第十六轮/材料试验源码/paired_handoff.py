from common import here, spin_sim, Hand, score, torch, np
from rhythm import Rhythm
from tactile_handoff import TactileHandoff
from isaacgym import gymtorch
from pathlib import Path
from scipy.spatial.transform import Rotation
import json
import argparse
import itertools

def verify_full_trace(pose, center, scores, initial_quats=None):
    m = pose.shape[1]
    if initial_quats is None:
        initial_quats = np.tile([0.,0.,0.,1.],(m,1))
    assert initial_quats.shape == (m,4)
    q = np.concatenate((initial_quats[None],pose[:,:,3:]))
    rot = Rotation.from_quat(q.reshape(-1,4))
    dx = (rot[m:]*rot[:-m].inv()).as_rotvec().reshape(3000,m,3)[:,:,0]
    xyz = pose[:,:,:3]
    escaped = ((np.linalg.norm(xyz-center,axis=2)>.11)|(xyz[:,:,2]<.18)).any(0)
    independent = score(dx,escaped,~np.isfinite(pose).all(axis=(0,2)),np.ones(m,bool))
    np.testing.assert_array_equal(scores['passed'],independent['passed'])
    np.testing.assert_array_equal(scores['drops'],escaped)
    for key in ('turns','last10','min2'):
        np.testing.assert_allclose(np.asarray(scores[key])[~escaped],np.asarray(independent[key])[~escaped],atol=.02)

@torch.no_grad()
def run(args):
    root = here/'run'
    params = json.loads((root/'rhythm_a7.json').read_text())[0]['params']
    if args.selected:
        chosen = json.loads((root/args.selected).read_text())['selected']
        candidates = [chosen for _ in args.delay_ms]
    else:
        candidates = list(itertools.product([.25,.65,1.2,2.0], [.5,1.5,3.0]))
    delays = [0] + (args.delay_ms if args.selected else [0]*len(candidates))
    settings = [None] + candidates
    seeds = args.seed
    n = args.n * len(seeds)
    sim = spin_sim(n*len(settings), 3010)
    ids = torch.arange(sim.num_envs, device='cuda:0')
    if args.cube_friction is not None:
        for env in sim.envs:
            cube = sim.gym.find_actor_handle(env, 'cube')
            props = sim.gym.get_actor_rigid_shape_properties(env, cube)
            for shape in props:
                shape.friction = args.cube_friction
            sim.gym.set_actor_rigid_shape_properties(env, cube, props)
            assert all(abs(v.friction-args.cube_friction)<1.e-5 for v in sim.gym.get_actor_rigid_shape_properties(env,cube))
    sim.reset_idx(ids)
    half_width = args.position_radius_mm / 1000.
    jitter = np.vstack([np.random.default_rng(s).uniform(-half_width,half_width,(args.n,3)) for s in seeds])
    sim.root_states[:,1,:3] = sim.cube_position + torch.as_tensor(np.tile(jitter,(len(settings),1)),device=ids.device)
    cube_ids = (2*ids+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(cube_ids),len(ids))
    sim.compute_observations()
    p = np.tile(params,(n,1))
    models = [Rhythm(p,ids.device)] + [TactileHandoff(p,ids.device,*c) for c in candidates]
    hand = Hand(sim)
    live = torch.ones_like(ids,dtype=torch.bool)
    dropped = torch.zeros_like(live)
    invalid = torch.zeros_like(live)
    observed_ticks = torch.zeros_like(ids)
    adjusted_ticks = torch.zeros_like(ids)
    delta = []
    poses = []
    for t in range(3000):
        h = hand.read()
        actions = []
        for i,model in enumerate(models):
            current = h[i*n:(i+1)*n]
            if delays[i]:
                # Hand.read returns observations 10, 5, 2 and 0 control ticks old.
                # Delay only tactile delivery. Encoder readings remain current.
                frame = {100:1,200:0}[delays[i]]
                current = current.clone()
                current[:,-1,-5:] = current[:,frame,-5:]
            actions.append(model(current))
        a = torch.cat(actions)
        if args.selected:
            observed_ticks += live.long()
            for i,model in enumerate(models[1:],1):
                sl = slice(i*n,(i+1)*n)
                adjusted_ticks[sl] += (model.last_correction & live[sl]).long()
        _,_,done,info = sim.step(a)
        delta.append(torch.where(live,info['rotation_toward_goal'],0.).cpu().numpy().copy())
        dropped |= live & info['drop'].bool()
        invalid |= live & info['invalid'].bool()
        live &= ~(done.bool() | info['invalid'].bool())
        if args.selected:
            poses.append(sim.root_states[:,1,:7].cpu().numpy().copy())
        if (t+1)%1000==0:
            print('simulation steps',t+1,flush=True)
    s = score(np.asarray(delta),dropped.cpu().numpy(),invalid.cpu().numpy(),live.cpu().numpy())
    if args.selected:
        pose = np.asarray(poses)
        verify_full_trace(pose, sim.cube_position.cpu().numpy(), s)
        np.savez_compressed(root/(args.out+'_trace.npz'),pose=pose,offsets=jitter)
    rows = []
    for i,setting in enumerate(settings):
        for b,seed in enumerate(seeds):
            base = slice(b*args.n,(b+1)*args.n)
            sl = slice(i*n+base.start,i*n+base.stop)
            val = {k:np.asarray(v)[sl] for k,v in s.items()}
            ref = np.asarray(s['passed'])[base]
            ok = val['passed']
            row = dict(seed=seed,setting=setting,additional_force_delay_ms=delays[i],passes=int(ok.sum()),drops=int(val['drops'].sum()),
                       rescued=np.flatnonzero(ok&~ref).tolist(),lost=np.flatnonzero(ref&~ok).tolist(),
                       net_turns=float(np.median(val['turns'])),min2_deg=float(np.median(val['min2'])),
                       corrected_fraction=float(models[i].adjusted[base].mean()/3000) if i else 0.,
                       trials={k:v.tolist() for k,v in val.items()})
            if args.selected:
                row['corrected_fraction']=float(adjusted_ticks[sl].sum()/observed_ticks[sl].sum())
            rows.append(row)
    best = max((r for r in rows if r['setting'] is not None),key=lambda r:(r['passes'],-r['drops'],r['min2_deg']))
    report = dict(base=params,seeds=seeds,n_per_seed=args.n,cube_friction=args.cube_friction,position_radius_mm=args.position_radius_mm,
                  hand_friction=sim.cfg['env']['friction'],selected=best['setting'],rows=rows)
    (root/(args.out+'.json')).write_text(json.dumps(report))
    print([(r['setting'],r['seed'],r['passes'],r['drops']) for r in rows],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--n',type=int,required=True);parser.add_argument('--seed',type=int,nargs='+',required=True)
    parser.add_argument('--selected');parser.add_argument('--out',required=True)
    parser.add_argument('--delay-ms',type=int,nargs='+',choices=(0,100,200),default=[0])
    parser.add_argument('--cube-friction',type=float)
    parser.add_argument('--position-radius-mm',type=float,default=.5)
    run(parser.parse_args())
