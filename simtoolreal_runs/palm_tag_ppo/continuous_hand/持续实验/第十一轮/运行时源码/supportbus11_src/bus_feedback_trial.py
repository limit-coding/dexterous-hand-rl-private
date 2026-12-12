"""Run the fused hand against time-aligned motor read/write traces and the two driver bounds."""
import argparse
import json

from cadenced_hand import CadencedHand
from common import here, np, torch
from cube_dynamics import set_cube_dynamics
from isaacgym import gymtorch
from matched_handoff import compare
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


def run(args,feedback_options=None):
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
    steps = args.steps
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
    state = {}

    def configure(sim, layout):
        assert sim.control == 'measured7' and sim.action_mode != 'residual'
        mass = estimate['slicer_mass_g']*.001
        moments = mass*.054**2/6*np.asarray(estimate['diag_ratios_to_uniform'])
        set_cube_dynamics(sim,[layout.ravel()],[mass],[moments])
        original = sim.pre_physics_step

        def apply(*a,**kw):
            reset = sim.reset_buf.bool().clone()
            original(*a,**kw)
            sim.motor_targets.copy_(torch.where(reset[:,None],sim.motor_targets,state['target']))
            sim.targets[:] = sim.closure_to_joints(sim.motor_targets)
            sim.gym.set_dof_position_target_tensor(sim.sim,gymtorch.unwrap_tensor(sim.targets))
        sim.pre_physics_step = apply
        if steps == 3000:
            ids = torch.as_tensor(layout[names.index(video_name)],device=sim.motor_targets.device)
            post = sim.post_physics_step
            state['joints'] = np.empty((steps,args.n,len(sim.canonical_indices)),np.float32)
            state['forces'] = np.empty((steps,args.n,len(sim.tip_indices)),np.float32)
            frame = 0
            def record():
                nonlocal frame
                post()
                state['joints'][frame] = sim.dof_states[ids][:,sim.canonical_indices,0].cpu().numpy()
                state['forces'][frame] = sim.contact_forces[ids][:,sim.tip_indices].norm(dim=-1).cpu().numpy()
                frame += 1
            sim.post_physics_step = record

    def policy(params,device,layout):
        state['layout'] = layout.copy()
        if feedback_options is None:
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
        if feedback_options is None:
            ctrl = GraspTransition(params,device,tiled_weights)
        else:
            from five_finger_support import SupportTransition
            settings = np.empty((len(params),3))
            settings[layout] = np.asarray(feedback_options)[:,None,:]
            ctrl = SupportTransition(params,device,tiled_weights,settings)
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
        replay[(layout[2:] if feedback_options is None else layout).ravel()] = True
        state['writes'] = torch.zeros(size,device=device,dtype=torch.long)
        state['lead_peak'] = torch.zeros(size,device=device)
        t = 0
        prior = None
        hold = None
        def command(raw):
            nonlocal t,prior,hold
            obs = hand.read(t,raw)
            history[t%depth] = (raw[:,-1,:7]+1)*.5
            old = (raw[:,-1,7:14]+1)*.5
            if hold is None:
                hold = old.clone()
            desired = hold if t<30 else ctrl.reference(obs)
            # An irregular event between ticks uses the latest already-computed absolute reference.
            target = torch.where(replay[:,None],prior if prior is not None else desired,desired)
            prior = desired
            goal_counts = tables.map(target).round()
            sent = tables.map(old).round()
            was_due = torch.zeros(size,device=device,dtype=torch.bool)
            for dt, indices in per_slot:
                gap = dt[t]
                due = gap>0
                observed = tables.map(history[indices[t]%depth,lanes]).round()
                bound = 8000*gap.clamp(max=.15)[:,None]
                candidate = (sent+(goal_counts-sent).clamp(-bound,bound)).round()
                candidate = observed+(candidate-observed).clamp(-1500,1500)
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

    rows = compare(args,[0]*len(names),configure,policy)
    lane_order = state['layout']
    for i,(row,name,lanes) in enumerate(zip(rows,names,lane_order)):
        expected = sum((dt>0).sum(0) for dt,_ in schedules[i])
        np.testing.assert_array_equal(state['writes'][lanes].cpu().numpy(),expected)
        peak = state['lead_peak'][lanes].max().item()
        assert peak <= 1500
        row.update(condition=name,hold_ticks=30,peak_lead_counts=peak,
                   writes_per_episode_minmax=[int(expected.min()),int(expected.max())])
    if feedback_options is not None:
        for row,setting in zip(rows,feedback_options):
            row.update(support_settings=setting,objective=float(np.mean(row['passed'])-.35*np.mean(row['drops'])))
    result = dict(seed=args.seed,frozen_adjustment=learned,selection_seed=select['seed'],frozen_entry=entry,entry_selection_seed=entry_select['seed'],n=args.n,steps=steps,phase=phase.tolist(),rows=rows,radius_mm=args.radius_mm)
    if feedback_options is not None:
        result.update(mode=args.mode,previous=args.previous)
    if steps == 3000:
        which = names.index(video_name)
        row = rows[which]
        good = np.flatnonzero(row['passed'])
        if len(good):
            turns = np.array(row['turns'])[good]
            trial = int(good[np.argmin(np.abs(turns-np.median(turns)))])
            lane = lane_order[which,trial]
            with np.load(root/(args.out+'_trace.npz')) as z:
                pose = z['pose'][:,lane:lane+1]
            ref = {k:[row[k][trial]] for k in ('passed','min2','turns','last10')}
            note = dict(seed=args.seed,n=args.n,cohort_passed=len(good),original_trial=trial,
                        condition=names[which],results={names[which]:ref})
            np.savez_compressed(root/(args.out+'_video.npz'),pose=pose,
                                joints=state['joints'][:,trial:trial+1],forces=state['forces'][:,trial:trial+1])
            (root/(args.out+'_video.json')).write_text(json.dumps(note,allow_nan=False))
    (root/(args.out+'.json')).write_text(json.dumps(result,allow_nan=False))
    print([(r['condition'],sum(r['passed']),sum(r['drops'])) for r in rows],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',required=True)
    run(p.parse_args())
