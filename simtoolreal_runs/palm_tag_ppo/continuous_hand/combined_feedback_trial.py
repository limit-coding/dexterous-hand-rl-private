"""Cross measured encoder timing with the drive count limit, then test the frozen learned stroke."""
import argparse
import json
from common import here, np, torch
from cadenced_hand import CadencedHand
from cube_dynamics import set_cube_dynamics
from encoder_cadence import acquisition_ticks
from matched_handoff import compare
from motor_slew import CountLimiter
from train_grasp_transition import GraspTransition


def run(args):
    root=here/'run'
    weights=json.loads((root/'entry_library8.json').read_text())['weights'][1]
    estimate=json.loads((root/'printed_cube_inertia.json').read_text())
    timing=json.loads((root/'encoder_cadence10.json').read_text())['smooth']['dt_s']
    cal=json.loads((root/'motor_counts11.json').read_text())
    select=json.loads((root/'fusion_slew11_select.json').read_text())
    assert select['seed']!=args.seed and select['mode']=='select'
    learned=next(v['adjustment'] for v in select['ranking'] if v['adjustment']!=[1.,1.,0.,0.,0.])
    names=('reference','cadence','slew','both','both_trained')
    rng=np.random.default_rng(np.random.SeedSequence([args.seed,317]))
    phases=rng.random(args.n)
    clock=acquisition_ticks(timing,phases,3000)
    def configure(sim,layout):
        assert abs(sim.cfg['env']['actionDelta']-.025)<1.e-7
        mass=estimate['slicer_mass_g']*.001
        moments=mass*.054**2/6*np.asarray(estimate['diag_ratios_to_uniform'])
        set_cube_dynamics(sim,[layout.ravel()],[mass],[moments])
    def make_policy(params,device,layout):
        schedule=np.empty((3000,len(params)),np.int32)
        rate=np.empty(len(params))
        for name,ids in zip(names,layout):
            schedule[:,ids]=clock if name in ('cadence','both','both_trained') else np.arange(3000)[:,None]
            rate[ids]=np.inf if name in ('reference','cadence') else 8000
            if name=='both_trained':
                params[ids,0]*=learned[0]
                params[ids,1]*=learned[1]
                params[ids,2]+=learned[2]
                params[ids,3]+=learned[3]
                params[ids,5]+=learned[4]
        hand=CadencedHand(schedule,device)
        limiter=CountLimiter(cal,rate,device)
        ctrl=GraspTransition(params,device,np.tile(weights,(len(params),1)))
        t=0
        def command(raw):
            nonlocal t
            sent=hand.read(t,raw)
            if t in (0,30,100,500,1500,2999):
                torch.testing.assert_close(sent[:,:,7:],raw[:,:,7:],rtol=0,atol=0)
                for order in (layout[0],layout[2]):
                    torch.testing.assert_close(sent[order],raw[order],rtol=0,atol=0)
            t+=1
            if t<=30:
                return torch.zeros((len(params),7),device=device)
            return limiter.apply((sent[:,-1,7:14]+1)*.5,ctrl(sent))
        return command
    args.steps=3000
    rows=compare(args,[0]*len(names),configure,make_policy)
    for name,row in zip(names,rows):
        row.update(condition=name,hold_ticks=30)
    result=dict(seed=args.seed,n=args.n,radius_mm=args.radius_mm,rows=rows,adjustment=learned,phases=phases.tolist())
    (root/(args.out+'.json')).write_text(json.dumps(result,allow_nan=False))
    print([(v['condition'],sum(v['passed']),sum(v['drops'])) for v in rows],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--radius-mm',type=float,required=True)
    p.add_argument('--out',required=True)
    run(p.parse_args())
