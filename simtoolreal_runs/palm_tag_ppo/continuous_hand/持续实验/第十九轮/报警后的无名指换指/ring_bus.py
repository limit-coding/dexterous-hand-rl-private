"""Run the fused hand against time-aligned motor read/write traces and the two driver bounds."""
import argparse
import json

from cadenced_hand import CadencedHand
from common import here, np, torch
from cube_dynamics import set_cube_dynamics
from isaacgym import gymtorch
from probe_handoff import compare
from paired_bus_clock import clocks
from train_grasp_transition import GraspTransition


class CountTables:
    def __init__(self, calibration, device):
        tables = [np.asarray(t) for t in calibration['tables']]
        width = max(map(len,tables))
        padded = [np.pad(t,((0,width-len(t)),(0,0)),mode='edge') for t in tables]
        self.x, self.y = torch.tensor(np.stack(padded),device=device,dtype=torch.float32).permute(2,0,1).contiguous()

    def map(self, values, inverse=False):
        a,b = (self.y,self.x) if inverse else (self.x,self.y)
        value = torch.maximum(a[:,:1],torch.minimum(a[:,-1:],values.T)).contiguous()
        hi = torch.searchsorted(a,value).clamp(1,a.shape[1]-1)
        lo = hi-1
        frac = (value-a.gather(1,lo))/(a.gather(1,hi)-a.gather(1,lo)).clamp_min(1.e-8)
        return torch.lerp(b.gather(1,lo),b.gather(1,hi),frac).T


def run(args,feedback_options=None,experiment=None):
    root = here/'run'
    feeds = json.loads((root/'paired_bus11.json').read_text())
    estimate = json.loads((root/'printed_cube_inertia.json').read_text())
    calibration = json.loads((root/'motor_counts11.json').read_text())
    weights = json.loads((root/'entry_library8.json').read_text())['weights'][1]
    names = ['regular_50','optimized_read_only','optimized_read_write','original_read_write']
    select = json.loads((root/'fusion_slew11_select.json').read_text())
    assert select['mode']=='select' and select['seed']!=args.seed
    learned = next(r['adjustment'] for r in select['ranking'] if r['adjustment']!=[1.,1.,0.,0.,0.])
    entry_select = json.loads((root/'fusion_slewentry11_select.json').read_text())
    assert entry_select['mode']=='select' and entry_select['seed']!=args.seed
    entry = max((r for r in entry_select['rows'] if any(r['entry'])),key=lambda r:r['score'])['entry']
    names.extend(['optimized_read_write_trained','optimized_read_write_entry','optimized_read_write_both'])
    rng = np.random.default_rng(np.random.SeedSequence([args.seed,296]))
    phase = rng.random(args.n)
    crossed = getattr(args,'cross_clocks',False)
    offsets = None
    if crossed:
        assert args.n==24*12 and args.steps==3000
        clock_rng = np.random.default_rng(np.random.SeedSequence([args.seed,381]))
        clock_phases = (np.arange(12)+clock_rng.random(12))/12
        unique_offsets = rng.uniform(-args.radius_mm,args.radius_mm,(24,3))*.001
        phase = np.tile(clock_phases,24)
        offsets = np.repeat(unique_offsets,12,axis=0)
    steps = args.steps
    endurance = getattr(args,'endurance',False)
    base = np.broadcast_to(np.arange(steps,dtype=np.int32)[:,None],(steps,args.n)).copy()
    optimized, fast_events = clocks(feeds['optimized'],phase,steps)
    slow, slow_events = clocks(feeds['original'],phase,steps)
    regular_dt = np.full_like(base,.02,dtype=np.float32)
    regular_dt[0] = 0.
    read_schedules = [base,optimized,optimized,slow,optimized,optimized,optimized]
    schedules = [[(regular_dt,base)],[(regular_dt,optimized)],fast_events,slow_events,fast_events,fast_events,fast_events]
    video_name = 'optimized_read_write_trained'
    if feedback_options is not None:
        names = ['fused_baseline'] + ['support_' + str(i) for i in range(1,len(feedback_options))]
        read_schedules = [optimized]*len(names)
        schedules = [fast_events]*len(names)
        video_name = names[-1]
    if endurance:
        assert steps==9000 and feedback_options is None
    if endurance and experiment is None:
        names = ['optimized_read_write','optimized_read_write_trained','optimized_read_write_entry','optimized_read_write_both']
        read_schedules = [optimized]*len(names)
        schedules = [fast_events]*len(names)
        video_name = 'optimized_read_write_entry'
    palm_test = getattr(args,'palm',False)
    if palm_test:
        from palm_contact_test import CONDITIONS
        assert steps == 3000 and not endurance and feedback_options is None
        names = list(CONDITIONS)
        schedules = [fast_events]*len(names)
        read_schedules = [optimized]*len(names)
        video_name = 'palm_cube_pair_disabled'
    send_test = getattr(args,'send_test',False)
    if send_test:
        assert not palm_test and not endurance and feedback_options is None
        fast = feeds['optimized']
        regular = dict(fast,write_s=np.linspace(0,fast['cycle_s'],len(fast['write_s']),endpoint=False).tolist())
        regular_reads, even_writes = clocks(regular,phase,steps)
        np.testing.assert_array_equal(regular_reads,optimized)
        names = ['measured','regular_send','startup_cap20','startup_cap36','startup_cap60']
        read_schedules = [optimized]*len(names)
        schedules = [fast_events,even_writes,fast_events,fast_events,fast_events]
        video_name = 'measured'
    incoming = getattr(args,'incoming_stroke',False)
    if incoming:
        assert feedback_options is not None
        names = ['phase_baseline']+['incoming_'+str(i) for i in range(1,len(feedback_options))]
        video_name = names[-1]
    if crossed:
        assert not (incoming or send_test or palm_test or endurance) and feedback_options is None
        names = ['replica_a','replica_b']
        schedules = [fast_events,fast_events]
        read_schedules = [optimized,optimized]
        video_name = names[0]
    if experiment is not None:
        assert not (crossed or incoming or send_test or palm_test) and feedback_options is None
        names = experiment.names
        schedules = [fast_events]*len(names)
        read_schedules = [optimized]*len(names)
        video_name = experiment.video_name
        if hasattr(experiment,'bus_schedule'):
            read_schedules,schedules = experiment.bus_schedule(phase,steps)
    state = {}

    def configure(sim, layout):
        assert sim.control == 'measured7' and sim.action_mode != 'residual'
        mass = estimate['slicer_mass_g']*.001
        moments = mass*.054**2/6*np.asarray(estimate['diag_ratios_to_uniform'])
        set_cube_dynamics(sim,[layout.ravel()],[mass],[moments])
        if experiment is not None:
            experiment.configure(sim,layout)
        if palm_test:
            from palm_contact_test import configure as configure_palm
            configure_palm(sim,layout)
        if incoming:
            state['reset_buffer'] = sim.reset_buf
        original = sim.pre_physics_step

        def apply(*a,**kw):
            reset = sim.reset_buf.bool().clone()
            original(*a,**kw)
            sim.motor_targets.copy_(torch.where(reset[:,None],sim.motor_targets,state['target']))
            sim.targets[:] = sim.closure_to_joints(sim.motor_targets)
            sim.gym.set_dof_position_target_tensor(sim.sim,gymtorch.unwrap_tensor(sim.targets))
        sim.pre_physics_step = apply
        if steps == 3000 or endurance:
            ids = torch.as_tensor(layout[names.index(video_name)],device=sim.motor_targets.device)
            post = sim.post_physics_step
            state['joints'] = np.empty((steps,args.n,len(sim.canonical_indices)),np.float32)
            state['forces'] = np.empty((steps,args.n,len(sim.tip_indices)),np.float32)
            frame = 0
            def record():
                nonlocal frame
                post()
                state['joints'][frame] = sim.dof_states[ids][:,sim.canonical_indices,0].cpu().numpy()
                if experiment is not None and hasattr(experiment,'video_forces'):
                    force = experiment.video_forces(ids)
                else:
                    force = sim.contact_forces[ids][:,sim.tip_indices].norm(dim=-1)
                state['forces'][frame] = force.cpu().numpy()
                frame += 1
            sim.post_physics_step = record

    def policy(params,device,layout):
        state['layout'] = layout.copy()
        if experiment is not None:
            selected = np.empty(0,dtype=int)
        elif palm_test or send_test or incoming or crossed:
            params[:,7] += entry[0]
            params[:,8] += entry[1]
            selected = np.empty(0,dtype=int)
        elif feedback_options is None:
            shifted = layout[[-2,-1]].ravel()
            params[shifted,7] += entry[0]
            params[shifted,8] += entry[1]
            selected = layout[[names.index('optimized_read_write_trained'),names.index('optimized_read_write_both')]].ravel()
        else:
            selected = layout.ravel()
        params[selected,0] *= learned[0]
        params[selected,1] *= learned[1]
        params[selected,2] += learned[2]
        params[selected,3] += learned[3]
        params[selected,5] += learned[4]
        tiled_weights = np.tile(weights,(len(params),1))
        if experiment is not None:
            if hasattr(experiment,'observe_bus'):
                experiment.observe_bus(optimized,fast_events)
            ctrl = experiment.controller(params,device,tiled_weights,layout,entry)
        elif feedback_options is None:
            ctrl = GraspTransition(params,device,tiled_weights)
        else:
            if incoming:
                from incoming_stroke import IncomingStroke as feedback_controller
            else:
                from five_finger_support import SupportTransition as feedback_controller
            settings = np.empty((len(params),3))
            settings[layout] = np.asarray(feedback_options)[:,None,:]
            ctrl = feedback_controller(params,device,tiled_weights,settings)
        tables = CountTables(calibration,device)
        size = len(params)
        reads = np.empty((steps,size),dtype=np.int32)
        per_slot = []
        for j in range(max(map(len,schedules))):
            dt = np.zeros((steps,size),dtype=np.float32)
            arrival = np.empty((steps,size),dtype=np.int32)
            for lanes,sched,updates in zip(layout,read_schedules,schedules):
                reads[:,lanes] = sched
                if j<len(updates):
                    dt[:,lanes],arrival[:,lanes] = updates[j]
                else:
                    arrival[:,lanes] = sched
            per_slot.append((torch.as_tensor(dt,device=device),torch.as_tensor(arrival,device=device).long()))
        hand = CadencedHand(reads,device)
        # A write can legitimately use a sample older than the one ready by the quantized end tick.
        depth = max(int((torch.arange(steps,device=device)[:,None]-indices).max().item())
                    for _,indices in per_slot)+1
        history = torch.zeros((depth,size,7),device=device)
        lanes = torch.arange(size,device=device)
        replay = torch.zeros(size,device=device,dtype=torch.bool)
        replay[(layout[2:] if feedback_options is None and not endurance and not palm_test and not send_test and not crossed and experiment is None else layout).ravel()] = True
        if send_test:
            start_cap = torch.empty(size,device=device)
            for ids,seconds in zip(layout,(.15,.15,.020,.036,.060)):
                start_cap[ids] = seconds
        state['writes'] = torch.zeros(size,device=device,dtype=torch.long)
        state['lead_peak'] = torch.zeros(size,device=device)
        t = 0
        prior = None
        hold = None
        nominal_prior = None
        if incoming:
            live = torch.ones(size,device=device,dtype=torch.bool)
            state['packets'] = torch.zeros((size,3),device=device,dtype=torch.long)
        def command(raw):
            nonlocal t,prior,hold,nominal_prior
            if experiment is not None and hasattr(experiment,'sample_touch'):
                raw = experiment.sample_touch(t,raw)
            obs = hand.read(t,raw)
            history[t%depth] = (raw[:,-1,:7]+1)*.5
            old = (raw[:,-1,7:14]+1)*.5
            if hold is None:
                hold = old.clone()
            desired = hold if t<30 else ctrl.reference(obs)
            # An irregular event between ticks uses the latest already-computed absolute reference.
            target = torch.where(replay[:,None],prior if prior is not None else desired,desired)
            prior_before=prior
            prior = desired
            goal_counts = tables.map(target).round()
            checking=40<=t<=73
            if checking:
                source=experiment.previous_nominal if t>40 else prior_before
                nominal_counts_check=tables.map(source).round()
            if 39<=t<=72:
                experiment.previous_nominal=experiment.nominal.clone()
            if incoming:
                live.logical_and_(~state['reset_buffer'].bool())
                nominal_goal = hold if nominal_prior is None else nominal_prior
                nominal_counts = tables.map(nominal_goal).round()
                nominal_prior = hold if t<30 else ctrl.nominal
            sent = tables.map(old).round()
            was_due = torch.zeros(size,device=device,dtype=torch.bool)
            for dt, indices in per_slot:
                gap = dt[t]
                due = gap>0
                observed = tables.map(history[indices[t]%depth,lanes]).round()
                gap_limit = torch.minimum(gap,start_cap) if send_test and t<=150 else gap.clamp(max=.15)
                bound = 8000*gap_limit[:,None]
                candidate = (sent+(goal_counts-sent).clamp(-bound,bound)).round()
                candidate = observed+(candidate-observed).clamp(-1500,1500)
                if checking:
                    other=(sent+(nominal_counts_check-sent).clamp(-bound,bound)).round()
                    other=observed+(other-observed).clamp(-1500,1500)
                    accepted=due&((candidate[:,2]-other[:,2]).abs()>=1)
                    experiment.changed+=accepted.long()
                if incoming:
                    comparable = due & live
                    requested = (goal_counts-nominal_counts).abs().amax(1)>=10
                    nominal_candidate = (sent+(nominal_counts-sent).clamp(-bound,bound)).round()
                    nominal_candidate = observed+(nominal_candidate-observed).clamp(-1500,1500)
                    changed = (candidate-nominal_candidate).abs().amax(1)>=10
                    state['packets'][:,0] += comparable
                    state['packets'][:,1] += comparable & requested
                    state['packets'][:,2] += comparable & changed
                sent = torch.where(due[:,None],candidate,sent)
                was_due |= due
                state['writes'] += due
                peak = (sent-observed).abs().amax(1)
                state['lead_peak'] = torch.maximum(state['lead_peak'],torch.where(due,peak,0.))
            state['target'] = torch.where(was_due[:,None],tables.map(sent,inverse=True),old)
            if t in (1,30,100,500,steps-1):
                diff = (tables.map(state['target'])-sent).abs()
                assert not (diff[was_due] > .51).any().item()
                torch.testing.assert_close(obs[:,-1,21:],raw[:,-1,21:],rtol=0,atol=0)
            t+=1
            return ((desired-old)/.025).clamp(-1,1)
        return command

    if endurance:
        from bus_endurance_checks import MinuteChecks
        checks = MinuteChecks(args,names)
        rows = compare(args,[0]*len(names),configure,policy,minute_callback=checks.record)
    else:
        if crossed:
            rows = compare(args,[0]*len(names),configure,policy,fixed_offsets=offsets)
        else:
            rows = compare(args,[0]*len(names),configure,policy)
    lane_order = state['layout']
    for i,(row,name,lanes) in enumerate(zip(rows,names,lane_order)):
        expected = sum((dt>0).sum(0) for dt,_ in schedules[i])
        np.testing.assert_array_equal(state['writes'][lanes].cpu().numpy(),expected)
        peak = state['lead_peak'][lanes].max().item()
        assert peak <= 1500
        if incoming:
            packets = state['packets'][lanes].cpu().numpy()
            assert (packets[:,2]<=packets[:,1]).all() and np.any(packets[:,0])
            if i==0:
                assert not packets[:,1:].any()
            row['live_writes_requested_accepted'] = packets.tolist()
        row.update(condition=name,hold_ticks=30,peak_lead_counts=peak,
                   writes_per_episode_minmax=[int(expected.min()),int(expected.max())])
    if feedback_options is not None:
        for row,setting in zip(rows,feedback_options):
            row.update(support_settings=setting,objective=float(np.mean(row['passed'])-.35*np.mean(row['drops'])))
    result = dict(seed=args.seed,frozen_adjustment=learned,selection_seed=select['seed'],frozen_entry=entry,entry_selection_seed=entry_select['seed'],n=args.n,steps=steps,phase=phase.tolist(),rows=rows,radius_mm=args.radius_mm)
    if experiment is not None:
        experiment.summarize(result)
    if crossed:
        result.update(unique_offsets_mm=(unique_offsets*1000).tolist(),clock_phases=clock_phases.tolist())
    if feedback_options is not None:
        result.update(mode=args.mode,previous=args.previous)
    if steps == 3000 or endurance:
        which = names.index(video_name)
        row = rows[which]
        good = np.flatnonzero(row['passed'])
        if len(good):
            with np.load(root/(args.out+'_trace.npz')) as saved:
                idx=lane_order[which,good]
                all_poses=saved['pose'][:,idx]
            np.savez_compressed(root/(args.out+'_successful_replay.npz'),pose=all_poses,
                                joints=state['joints'][:,good],forces=state['forces'][:,good],
                                arms=np.repeat(names[which],len(good)),trials=good,seed=args.seed)
            turns = np.array(row['turns'])[good]
            trial = int(good[np.argmin(np.abs(turns-np.median(turns)))])
            lane = lane_order[which,trial]
            with np.load(root/(args.out+'_trace.npz')) as z:
                pose = z['pose'][:,lane:lane+1]
            ref = {k:[row[k][trial]] for k in ('passed','min2','turns','last10')}
            note = dict(seed=args.seed,n=args.n,cohort_passed=len(good),original_trial=trial,
                        condition=names[which],results={names[which]:ref})
            if experiment is not None and hasattr(experiment,'video_forces'):
                note['force_channel'] = 'actor_held_five_magnitudes_N'
            np.savez_compressed(root/(args.out+'_video.npz'),pose=pose,
                                joints=state['joints'][:,trial:trial+1],forces=state['forces'][:,trial:trial+1])
            (root/(args.out+'_video.json')).write_text(json.dumps(note,allow_nan=False))
    (root/(args.out+'.json')).write_text(json.dumps(result,allow_nan=False))
    print([(r['condition'],sum(r['passed']),sum(r['drops'])) for r in rows],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cross-clocks',action='store_true')
    p.add_argument('--send-test',action='store_true')
    p.add_argument('--palm',action='store_true')
    p.add_argument('--endurance',action='store_true')
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',required=True)
    run(p.parse_args())
