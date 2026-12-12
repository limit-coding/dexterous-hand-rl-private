"""Test a fixed early correction with each previously frozen opening under matched broad placement."""
import argparse
import json

from common import here, np, torch
from matched_handoff import compare
from warning_recovery import Recovery


def run(args):
    root=here/'run'
    library=json.loads((root/'entry_library8.json').read_text())
    pulse=json.loads((root/'fusion_warning_fit6.json').read_text())['selected']
    levels=[(entry,apply) for entry in range(len(library['names'])) for apply in (False,True)]

    def policy(params,device,layout):
        weights=np.empty((len(params),8))
        pulses=np.zeros((len(params),7))
        for i,(entry,apply) in enumerate(levels):
            weights[layout[i]]=library['weights'][entry]
            if apply:
                pulses[layout[i]]=pulse
        controller=Recovery(params,device,weights,pulses)
        controller.alarm.fill_(True)
        tick=0

        def action(obs):
            nonlocal tick
            tick+=1
            if tick<=30:
                return torch.zeros((len(obs),7),device=device)
            return controller(obs)
        return action

    args.steps=3000
    args.radius_mm=3.
    rows=compare(args,[0]*len(levels),batched_policy=policy)
    for row,(entry,apply) in zip(rows,levels):
        row.update(entry=library['names'][entry],apply=apply,hold_ticks=30)
    result=dict(seed=args.seed,n=args.n,steps=args.steps,radius_mm=args.radius_mm,pulse=pulse,library=library,rows=rows)
    (root/(args.out+'.json')).write_text(json.dumps(result,allow_nan=False))
    print([(v['entry'],v['apply'],sum(v['passed']),sum(v['drops'])) for v in rows],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',required=True)
    run(p.parse_args())
