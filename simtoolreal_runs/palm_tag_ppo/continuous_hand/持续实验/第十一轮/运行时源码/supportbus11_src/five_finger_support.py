"""Try bounded support-finger corrections using tactile load and encoder tracking jointly."""
import argparse
import itertools
import json

from common import here, torch
from train_grasp_transition import GraspTransition


class SupportTransition(GraspTransition):
    def __init__(self, params, device, weights, settings):
        super().__init__(params, device, weights)
        self.reference_load = torch.tensor([1.,1.,2.], device=device)
        self.settings = torch.as_tensor(settings, device=device, dtype=torch.float32)

    def reference(self, history):
        t = self.t * .02
        desired = super().reference(history)
        amplitude, window, use_force = self.settings.T
        active = ((window-t)/.3).clamp(0,1)*min(t/.2,1.)
        fingers = [0,1,3]   # Index, middle and little motors, in simulation motor order.
        current = history[:,-1]
        error = (current[:,7:14]-current[:,:7])[:,fingers]*.5
        closing_room = (1-error.clamp(min=0)/.075).clamp(0,1)
        # Targets use only the sign of the load discrepancy; amplitudes bound the motor offsets.
        force = history[:,[0,1,3],-5:].expm1().mean(1)[:,[1,2,4]]
        load_response = (1-force/self.reference_load).clamp(-1,1)
        response = torch.where(use_force[:,None]>0,load_response,1.)
        # For increased closure, taper the correction as the encoder falls behind the target.
        response = torch.where(response>0,response*closing_room,response)
        desired[:,fingers] = (desired[:,fingers]+amplitude[:,None]*active[:,None]*response).clamp(0,1)
        return desired


def run_search(args):
    from bus_feedback_trial import run
    base = [0.,3.2,1.]
    if args.mode == 'fit':
        opts = [base]+[list(x)+[1.] for x in itertools.product((.008,.018,.032),(2.0,3.2,7.0))]
    else:
        parent = json.loads((here/'run'/(args.previous+'.json')).read_text())
        assert parent['seed']!=args.seed
        ranked = sorted(parent['rows'][1:],key=lambda r:r['objective'],reverse=True)
        if args.mode == 'select':
            opts = [base]+[r['support_settings'] for r in ranked[:4]]
        else:
            chosen = ranked[0]['support_settings']
            opts = [base,[chosen[0],chosen[1],0.],chosen]
    run(args,feedback_options=opts)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['fit','select','validate'],required=True)
    p.add_argument('--previous')
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',required=True)
    run_search(p.parse_args())
