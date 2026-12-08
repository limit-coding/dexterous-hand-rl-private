"""Tune the steady finger targets while retaining physical palm contacts and tactile handoffs."""
import argparse
import json
from common import here, np, torch
from matched_handoff import compare
from tactile_handoff import TactileHandoff


def update_steady_targets(policy, adjustments, original_means):
    pulsed = adjustments.shape[1] == 4
    if policy.t >= 160 and (policy.t <= 210 or pulsed):
        blend = .5*(1.-np.cos(np.pi*min(policy.t-160,50)/50))
        if pulsed:
            distance = ((policy.phase - adjustments[:,3] + .5).remainder(1.) - .5).abs()
            pulse = .5*(1.+torch.cos(np.pi*(distance/.225).clamp(max=1.)))
            blend = blend*pulse[:,None]
        policy.p[:,2:5] = original_means + blend*adjustments[:,:3]


class SteadyTargets(TactileHandoff):
    def __init__(self, params, device, adjustments):
        super().__init__(params,device,.25,1.5)
        self.adjustments = torch.as_tensor(adjustments,device=device,dtype=torch.float32)
        self.original_means = self.p[:,2:5].clone()

    def reference(self,h):
        # Same startup and gait rate in every group; only change the three existing mean-target parameters.
        update_steady_targets(self, self.adjustments, self.original_means)
        return super().reference(h)


def run(args):
    root=here/'run'
    if args.frozen:
        chosen = json.loads((root/args.frozen).read_text())['adjustment']
        candidates = [[0.]*len(chosen), chosen]
    elif args.pulsed:
        candidates = [[0.,0.,0.,0.]] + [[amplitude,0.,0.,phase] for amplitude in (-.012,-.025,-.035)
                                         for phase in (0.,.875)]
    else:
        # Ring, thumb, pinky mean flexion, in normalized motor travel.
        candidates = [[0.,0.,0.], [.035,0.,0.], [-.035,0.,0.], [0.,.035,0.], [0.,-.035,0.],
                      [0.,0.,.035], [0.,0.,-.035], [.025,-.025,0.], [-.025,.025,0.]]
    def policy(params, device, layout):
        adjustments = np.zeros((layout.size,len(candidates[0])),np.float32)
        adjustments[layout] = np.asarray(candidates)[:,None,:]
        return SteadyTargets(params,device,adjustments)
    rows=compare(args,[0]*len(candidates),batched_policy=policy,trace_stride=5)
    for row, adjustment in zip(rows,candidates):
        row['adjustment']=adjustment
    (root/(args.out+'.json')).write_text(json.dumps(dict(seed=args.seed,n=args.n,steps=args.steps,
                          radius_mm=args.radius_mm,frozen=args.frozen,rows=rows),allow_nan=False))
    print([(r['adjustment'],sum(r['passed']),sum(r['drops'])) for r in rows],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',choices=(1000,3000),type=int,required=True)
    p.add_argument('--radius-mm',type=float,required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--frozen')
    p.add_argument('--pulsed',action='store_true')
    run(p.parse_args())
