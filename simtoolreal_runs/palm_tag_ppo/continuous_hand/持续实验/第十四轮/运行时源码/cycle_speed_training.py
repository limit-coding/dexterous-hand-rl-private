"""Redistribute motion through the steady finger cycle while keeping its period and path."""
import argparse
import itertools
import json

from common import here, np, torch
from train_grasp_transition import GraspTransition


class WarpedStroke(GraspTransition):
    def __init__(self,params,device,weights,settings):
        super().__init__(params,device,weights)
        self.amplitude,self.warp_center = torch.as_tensor(settings,device=device,dtype=torch.float32).T

    def reference(self,history):
        local_time = self.t*.02
        if local_time <= 3.4:
            return super().reference(history)
        # The second harmonic can redistribute speed at both handoffs per cycle.
        # The bounded displacement keeps phase increasing; both fingers share the same clock.
        blend = min(1.,(local_time-3.4)/.8)
        clock = self.phase
        self.phase = clock + blend*self.amplitude*(4*np.pi*(clock.remainder(1.)-self.warp_center)).sin()
        ref = super().reference(history)
        clock += (local_time >= self.p[:,7])*.02*self.p[:,0]
        self.phase = clock
        return ref


class CycleStudy:
    def __init__(self,args):
        self.args = args
        base = [0.,.25]
        if args.mode == 'fit':
            # Allow a lead relative to measured motion to account for contact and motor lag.
            self.options = [base]+[list(x) for x in itertools.product((-.025,-.0125,.0125,.025),(.08,.16,.25))]
        else:
            prior = json.loads((here/'run'/(args.previous+'.json')).read_text())
            assert prior['seed'] != args.seed
            ranked = sorted(prior['rows'][1:],key=lambda r:r['utility'],reverse=True)
            self.options = [base]+[r['setting'] for r in ranked[:(4 if args.mode=='select' else 1)]]
        self.names = [f'cycle_{i}' for i in range(len(self.options))]
        self.video_name = self.names[-1]

    def configure(self,sim,layout):
        self.layout = layout
        after = sim.post_physics_step
        self.backward = torch.zeros_like(sim.reset_buf)
        self.window = torch.zeros_like(sim.rew_buf)
        self.n_windows = 0
        step = 0
        def measure():
            nonlocal step
            after()
            if step >= 250:
                self.window += sim.extras['rotation_toward_goal']
                if (step+1)%5 == 0:
                    self.backward += (self.window<0).long()
                    self.n_windows += 1
                    self.window.zero_()
            step += 1
        sim.post_physics_step = measure

    def controller(self,params,device,weights,layout,entry):
        params[:,7] += entry[0]
        params[:,8] += entry[1]
        settings = np.empty((len(params),2))
        for setting,lanes in zip(self.options,layout):
            settings[lanes] = setting
        return WarpedStroke(params,device,weights,settings)

    def summarize(self,result):
        assert self.n_windows == (self.args.steps-250)//5
        rates = self.backward.cpu().numpy()/self.n_windows
        for row,setting,lanes in zip(result['rows'],self.options,self.layout):
            passed = np.asarray(row['passed'])
            valid_rates = rates[lanes][passed]
            penalty = np.mean(valid_rates) if len(valid_rates) else 1.
            # Only the surviving fully qualified trajectories contribute motion quality.
            row.update(setting=setting,backward_per_pass=valid_rates.tolist(),bins=self.n_windows,
                       utility=float(np.mean(passed)-.35*np.mean(row['drops'])-.15*penalty))
        result.update(mode=self.args.mode,previous=self.args.previous)


if __name__ == '__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--mode',required=True,choices=['fit','select','validate'])
    p.add_argument('--previous')
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    run(args,experiment=CycleStudy(args))
