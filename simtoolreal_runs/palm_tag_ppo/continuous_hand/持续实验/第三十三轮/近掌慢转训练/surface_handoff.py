"""Run matched starting offsets through the frozen fusion controller."""
import json
from common import Hand, here, np, score, spin_sim, torch
from isaacgym import gymtorch
from paired_handoff import verify_full_trace
from tactile_handoff import TactileHandoff


@torch.no_grad()
def compare(args, ticks, configure_scene=None, batched_policy=None, trace_stride=None, offset_scales=None, initial_quats=None, minute_callback=None, fixed_offsets=None):
    root = here / 'run'
    n = args.n
    rng = np.random.default_rng(args.seed)
    offsets = rng.uniform(-args.radius_mm, args.radius_mm, (n,3))/1000
    if fixed_offsets is not None:
        offsets = np.asarray(fixed_offsets,dtype=float)
        assert offsets.shape==(n,3) and np.all(np.abs(offsets)<=args.radius_mm/1000+1.e-12)
    layout = rng.permutation(len(ticks)*n).reshape(len(ticks),n)
    total = layout.size
    torch.manual_seed(args.seed)
    if args.setter=='spawn':
        import os
        xyz=np.asarray(args.fixture_xyz_mm)*.001
        created=np.empty((total,3))
        created[layout]=offsets[None,:,:]+xyz[:,None,:]
        record=root/(args.out+'_created.npy')
        np.save(record,created)
        os.environ['GMH15_SPAWN_OFFSETS']=str(record)
    import os
    coefficients = np.empty((total, 7))
    coefficients[layout] = np.asarray(args.coefficients)[:, None, :]
    path = root / (args.out + '_materials.npy')
    np.save(path, coefficients)
    os.environ['GMH15_FINGER_MATERIALS'] = str(path)
    modes=np.empty(total,dtype=int)
    assert args.domain in ('normal','high')
    modes.fill(0 if args.domain=='normal' else 3)
    mpath=root/(args.out+'_modes.npy')
    np.save(mpath,modes)
    os.environ['GMH15_PAIR_MODE']=str(mpath)
    sim = spin_sim(total, args.steps+10)
    device = sim.root_states.device
    idx = torch.as_tensor(layout, device=device)
    ids = torch.arange(total,device=device)
    if configure_scene is not None:
        configure_scene(sim, layout)
    applied_offsets = offsets
    if offset_scales is not None:
        scales = np.asarray(offset_scales, dtype=float)
        assert scales.shape == (len(ticks), 3)
        applied_offsets = offsets[None] * scales[:, None]
    if hasattr(args,'fixture_xyz_mm'):
        fixture=np.asarray(args.fixture_xyz_mm,dtype=float)
    else:
        fixture=np.zeros((len(ticks),3))
        fixture[:,1]=args.fixture_y_mm
    assert fixture.shape==(len(ticks),3) and offset_scales is None and fixed_offsets is None
    applied_offsets=np.broadcast_to(offsets,(len(ticks),n,3)).copy()
    applied_offsets+=fixture[:,None,:]*.001
    if args.setter=='spawn':
        assert hasattr(sim,'spawn_offsets') and sim.spawn_offsets is not None
        sim.reset_idx(ids)
    elif args.setter=='single':
        # In reset_idx the engine receives exactly one indexed root write.
        # Offsets replace its usual per-environment jitter only for this reset.
        saved_center=sim.cube_position
        ordered=torch.empty((total,3),dtype=torch.float32,device=device)
        ordered[idx]=torch.as_tensor(applied_offsets,device=device,dtype=torch.float32)
        random_state=torch.cuda.get_rng_state(device)
        reset_jitter=(torch.rand((total,3),device=device)*2-1)*.0005
        torch.cuda.set_rng_state(random_state,device)
        sim.cube_position=saved_center+ordered-reset_jitter
        sim.reset_idx(ids)
        sim.cube_position=saved_center
    else:
        sim.reset_idx(ids)
        sim.root_states[idx,1,:3] = sim.cube_position + torch.as_tensor(applied_offsets,dtype=torch.float32,device=device)
    flat_quats = None
    if initial_quats is not None:
        rotations = np.asarray(initial_quats)
        assert rotations.shape == (len(ticks), n, 4)
        np.testing.assert_allclose(np.linalg.norm(rotations, axis=-1), 1., atol=1.e-6)
        sim.root_states[idx,1,3:7] = torch.as_tensor(rotations, dtype=torch.float32, device=device)
        sim.prev_cube_quat[:] = sim.root_states[:,1,3:7]
        flat_quats = sim.prev_cube_quat.cpu().numpy().copy()
        np.testing.assert_allclose(flat_quats[layout], rotations, atol=1.e-7)
    if fixed_offsets is not None:
        np.testing.assert_allclose((sim.root_states[idx,1,:3]-sim.cube_position).cpu().numpy(),
                                   np.broadcast_to(offsets,(len(ticks),n,3)),atol=3.e-8)
        assert torch.equal(sim.dof_states[idx[0]],sim.dof_states[idx[1]])
        assert torch.equal(sim.motor_targets[idx[0]],sim.motor_targets[idx[1]])
    initial=sim.root_states[idx,1,:7].cpu().numpy()
    initial_joints=sim.dof_states[:,sim.canonical_indices,0][idx].cpu().numpy()
    np.testing.assert_allclose(initial[:,:,:3]-sim.cube_position.cpu().numpy(),applied_offsets,atol=3.e-8)
    np.testing.assert_allclose(initial[:,:,3:],np.broadcast_to([0,0,0,1],initial[:,:,3:].shape),atol=1.e-7)
    np.testing.assert_allclose(initial_joints,np.broadcast_to(initial_joints[0],initial_joints.shape),atol=1.e-7)
    np.savez_compressed(root/(args.out+'_initial.npz'),pose=initial,joints=initial_joints,
                        offset_xyz_mm=fixture,jitter_m=offsets,layout=layout,seed=args.seed)
    cube = (2*ids+1).int()
    if args.setter=='double':
        sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(cube),total)
    sim.compute_observations()
    p = np.tile(json.loads((root/'rhythm_a7.json').read_text())[0]['params'],(n,1))
    if batched_policy is None:
        models = [TactileHandoff(p,device,.25,1.5) for _ in ticks]
    else:
        assert not any(ticks)
        controller = batched_policy(np.tile(p,(len(ticks),1)),device,layout)
    stride = 1 if args.steps == 3000 or minute_callback is not None else trace_stride
    debug=[]
    body_states=[]
    joint_samples=[]
    from isaacgym import gymapi
    cube_actor=sim.gym.find_actor_handle(sim.envs[0],"cube")
    body_index=sim.gym.get_actor_rigid_body_index(sim.envs[0],cube_actor,0,gymapi.DOMAIN_ENV)
    hand = Hand(sim)
    live = torch.ones_like(ids,dtype=torch.bool)
    drops = torch.zeros_like(live)
    invalid = torch.zeros_like(live)
    deltas, poses = [], []
    if minute_callback is not None:
        assert args.steps % 3000 == 0 and initial_quats is None
        first_end = torch.full_like(ids,-1)
        first_drop = first_end.clone()
        first_invalid = first_end.clone()
    for t in range(args.steps):
        obs = hand.read()
        if batched_policy is None:
            actions = torch.zeros((total,7),device=device)
            for wait, order, model in zip(ticks,idx,models):
                if t >= wait:
                    actions[order] = model(obs[order])
        else:
            actions = controller(obs)
        if t<3:
            debug.append(sim.root_states[idx,1].cpu().numpy().copy())
        _,_,done,info = sim.step(actions)
        if t<3:
            debug.append(sim.root_states[idx,1].cpu().numpy().copy())
            body_states.append(sim.rigid_states[idx,body_index].cpu().numpy().copy())
            joint_samples.append(sim.dof_states[idx][:,:,sim.canonical_indices,0].cpu().numpy().copy())
            np.testing.assert_allclose(body_states[-1][:,:,:3],debug[-1][:,:,:3],atol=2.e-6,rtol=0)
        if t==2:
            np.savez_compressed(root/(args.out+'_probe.npz'),states=debug,initial=initial,bodies=body_states,joints=joint_samples,initial_joints=initial_joints,
                                shifts=fixture,layout=layout,seed=args.seed)
        deltas.append(torch.where(live,info['rotation_toward_goal'],0.).cpu().numpy().copy())
        drops |= live & info['drop'].bool()
        invalid |= live & info['invalid'].bool()
        if minute_callback is not None:
            first_end[live & (done.bool() | info['invalid'].bool())] = t+1
            first_drop[live & info['drop'].bool()] = t+1
            first_invalid[live & info['invalid'].bool()] = t+1
        live &= ~(done.bool() | info['invalid'].bool())
        if stride and (t+1) % stride == 0:
            poses.append(sim.root_states[:,1,:7].cpu().numpy().copy())
        if minute_callback is not None and (t+1)%3000==0:
            metrics = minute_callback(np.asarray(deltas),np.asarray(poses),first_end.cpu().numpy(),
                                      first_drop.cpu().numpy(),first_invalid.cpu().numpy(),sim.cube_position.cpu().numpy(),layout)
        if (t+1)%500 == 0:
            print('simulation steps',t+1,flush=True)
    delta = np.asarray(deltas)
    if minute_callback is not None:
        assert len(delta)==args.steps and len(poses)==args.steps
    elif args.steps == 3000:
        metrics = score(delta,drops.cpu().numpy(),invalid.cpu().numpy(),live.cpu().numpy())
        pose = np.asarray(poses)
        verify_full_trace(pose,sim.cube_position.cpu().numpy(),metrics,flat_quats)
    else:
        cum = np.vstack((np.zeros(total),delta.cumsum(0,dtype=float)))
        min2 = np.rad2deg(cum[100:]-cum[:-100]).min(0)
        turns = cum[-1]/(2*np.pi)
        passed = live.cpu().numpy() & (min2>=15) & (turns>=args.steps*.002)
        metrics = dict(passed=passed,drops=drops.cpu().numpy(),min2=min2,turns=turns)
        if args.steps == 1000:
            tail = (cum[-1]-cum[-501])/(2*np.pi)
            metrics['passed'] &= tail >= 1.
            metrics['last10'] = tail
    if stride:
        np.savez_compressed(root/(args.out+'_trace.npz'),pose=np.asarray(poses),offsets=offsets,layout=layout,
                            pose_ticks=np.arange(stride,args.steps+1,stride),
                            **({} if offset_scales is None else dict(applied_offsets=applied_offsets)),
                            **({} if flat_quats is None else dict(initial_quats=flat_quats)))
    rows = [dict(hold_ticks=wait, **{k:np.asarray(v)[order].tolist() for k,v in metrics.items()})
            for wait,order in zip(ticks,layout)]
    return rows
