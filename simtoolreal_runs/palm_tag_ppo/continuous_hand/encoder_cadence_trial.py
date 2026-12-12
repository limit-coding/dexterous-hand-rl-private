"""Run frozen encoder-plus-touch control with measured encoder timing and bounded extrapolation."""
import argparse
import json

from common import here, np, torch
from cube_dynamics import set_cube_dynamics
from cadenced_hand import CadencedHand
from encoder_cadence import acquisition_ticks
from matched_handoff import compare
from train_grasp_transition import GraspTransition


def run(args):
    root = here/'run'
    timing = json.loads((root/'encoder_cadence10.json').read_text())
    estimate = json.loads((root/'printed_cube_inertia.json').read_text())
    weights = json.loads((root/'entry_library8.json').read_text())['weights'][1]
    phase = np.random.default_rng(np.random.SeedSequence([args.seed,317])).random(args.n)
    names = ['clean','regular','smooth_replay','original_replay','smooth_predict']
    def configure(sim,layout):
        mass=estimate['slicer_mass_g']*.001
        moment=mass*.054**2/6*np.array(estimate['diag_ratios_to_uniform'])
        set_cube_dynamics(sim, [layout.ravel()], [mass], [moment])
    def make_policy(params,device,layout):
        smooth=np.asarray(timing['smooth']['dt_s'])
        base=np.broadcast_to(np.arange(3000)[:,None],(3000,args.n))
        cadence=acquisition_ticks(smooth,phase,3000)
        schedules=[base,acquisition_ticks([smooth.mean()],phase,3000),cadence,
                   acquisition_ticks(timing['original']['dt_s'],phase,3000),cadence]
        schedule=np.empty((3000,len(params)),np.int32)
        for order,slots in zip(layout,schedules):
            schedule[:,order]=slots
        sensor=CadencedHand(schedule,device,layout[-1])
        ctrl=GraspTransition(params,device,np.tile(weights,(len(params),1)))
        t=0
        def action(raw):
            nonlocal t
            sent=sensor.read(t,raw)
            if t in (0,30,200,1200,2999):
                # Encoder substitution must preserve all other channels, including the entire tactile history.
                torch.testing.assert_close(sent[:,:,7:],raw[:,:,7:],rtol=0,atol=0)
                torch.testing.assert_close(sent[layout[0]],raw[layout[0]],rtol=0,atol=0)
            cmd=torch.zeros((len(params),7),device=device) if t<30 else ctrl(sent)
            t+=1
            return cmd
        return action
    args.steps=3000
    rows=compare(args,[0]*len(names),configure,make_policy)
    for name,row in zip(names,rows):
        row.update(condition=name,hold_ticks=30)
    report=dict(seed=args.seed,n=args.n,radius_mm=args.radius_mm,rows=rows,phase=phase.tolist(),
                cadence_sha={k:v['sha256'] for k,v in timing.items()},weights=weights)
    (root/(args.out+'.json')).write_text(json.dumps(report,allow_nan=False))
    print([(r['condition'],sum(r['passed']),sum(r['drops'])) for r in rows],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--radius-mm',type=float,required=True)
    p.add_argument('--out',required=True)
    run(p.parse_args())
