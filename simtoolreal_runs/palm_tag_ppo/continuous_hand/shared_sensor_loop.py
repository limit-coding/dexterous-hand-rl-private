"""Train fused strokes under a modeled shared 10 Hz polling and command loop."""
import argparse
import itertools
import json
from common import here, np, torch
from train_grasp_transition import GraspTransition


class SharedLoop:
    def __init__(self,args):
        self.args = args
        base = [1.,1.,0.,0.]
        if args.mode == 'fit':
            rng = np.random.default_rng(np.random.SeedSequence([args.seed,2813]))
            m = 15
            grid = np.column_stack([(rng.permutation(m)+rng.random(m))/m for _ in base])
            self.options = [base] + ([.65,.78,-.15,-.09]+grid*[.50,.44,.30,.18]).tolist()
        else:
            prior = json.loads((here/'run'/(args.previous+'.json')).read_text())
            assert prior['seed'] != args.seed
            ranking = sorted(prior['candidates'][1:],key=lambda r:r['ranking_score'],reverse=True)
            self.options = [base]+[r['setting'] for r in ranking[:(4 if args.mode=='select' else 1)]]
        self.arms = list(itertools.product(range(len(self.options)),(0,2)))
        self.names = [f'stroke_{i}_touch_age_{lag*20}ms' for i,lag in self.arms]
        self.video_name = self.names[-1]

    def bus_schedule(self,phase,steps):
        # Each lane has a random polling phase, shared across all its matched arms.
        first = np.floor(phase*5).astype(int)
        tick = np.arange(steps,dtype=np.int32)[:,None]
        due = ((tick-first)%5 == 0) & (tick>0)
        self.reads = np.maximum.accumulate(np.where(due,tick,0),axis=0)
        dt = np.where(due,.1,0.).astype(np.float32)
        self.first = first
        return [self.reads]*len(self.arms), [[(dt,self.reads)]]*len(self.arms)

    def configure(self,sim,layout):
        self.sim = sim
        delayed = [lanes for (_,lag),lanes in zip(self.arms,layout) if lag]
        self.delayed = torch.as_tensor(np.concatenate(delayed),device=sim.motor_targets.device)
        schedule = np.empty((len(self.reads),layout.size),dtype=bool)
        for lanes in layout:
            schedule[:,lanes] = self.reads == np.arange(len(self.reads))[:,None]
        self.due = torch.as_tensor(schedule,device=sim.motor_targets.device)
        self.buffer = torch.empty((3,layout.size,5), device=sim.motor_targets.device)
        self.applied = None

    def sample_touch(self,tick,raw):
        f = self.sim.contact_forces[:,self.sim.tip_indices].norm(dim=-1).clamp(max=20).log1p()
        self.buffer[tick%3] = f
        sample = f.clone()
        sample[self.delayed] = self.buffer[max(0,tick-2)%3,self.delayed]
        if tick == 0:
            self.applied = sample
        else:
            self.applied = torch.where(self.due[tick,:,None],sample,self.applied)
        raw = raw.clone()
        raw[:,-1,-5:] = self.applied
        return raw

    def controller(self,params,device,weights,layout,entry):
        params[:,7] += entry[0]
        params[:,8] += entry[1]
        for (i,_),lanes in zip(self.arms,layout):
            freq,amp,phase,relative = self.options[i]
            params[lanes,0] *= freq
            params[lanes,1] *= amp
            params[lanes,8] += phase
            params[lanes,5] += relative
        return GraspTransition(params,device,weights)

    def summarize(self,result):
        candidates = []
        for i,setting in enumerate(self.options):
            scores = []
            for row,(_,lag) in zip(result['rows'][2*i:2*i+2],self.arms[2*i:2*i+2]):
                row.update(setting=setting,touch_age_ms=20*lag)
                score = np.mean(row['passed']) - .35*np.mean(row['drops'])
                # A bounded tie breaker favors trials closer to the slowest-window requirement.
                progress = np.clip((np.asarray(row['min2'])+15)/30,0,1)
                scores.append(float(score + .02*progress.mean()))
                assert 0 <= row['writes_per_episode_minmax'][1]-row['writes_per_episode_minmax'][0] <= 1
                assert abs(row['writes_per_episode_minmax'][0] - self.args.steps/5) <= 1
            candidates.append(dict(setting=setting,ranking_score=min(scores),by_age=scores))
        result.update(mode=self.args.mode,previous=self.args.previous,first_slot=self.first.tolist(),
                      clock='modeled regular shared 10Hz; sample at write tick; previous control reference',
                      candidates=candidates)


if __name__ == '__main__':
    from bus_feedback_trial import run
    p = argparse.ArgumentParser()
    p.add_argument('--mode',choices=['fit','select','validate'],required=True)
    p.add_argument('--seed',required=True,type=int)
    p.add_argument('--n',required=True,type=int)
    p.add_argument('--steps',required=True,type=int)
    p.add_argument('--previous')
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    args = p.parse_args()
    run(args,experiment=SharedLoop(args))
