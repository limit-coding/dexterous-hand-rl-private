"""Compare short fixed-target settling periods before the frozen encoder/tactile policy starts."""
import argparse
import json
from common import here, np
from matched_handoff import compare


def run(args):
    root = here / 'run'
    if args.frozen:
        ticks = [0, json.loads((root / args.frozen).read_text())['selected_hold_ticks']]
    else:
        ticks = [0, 5, 10, 20, 30]
    rows = compare(args, ticks)
    n = args.n
    best = max(rows[1:],key=lambda r:(sum(r['passed']),-sum(r['drops']),np.median(r['min2'])))
    report = dict(seed=args.seed,radius_mm=args.radius_mm,n=n,steps=args.steps,dt_s=.02,
                  selected_hold_ticks=best['hold_ticks'],frozen_from=args.frozen,rows=rows)
    (root/(args.out+'.json')).write_text(json.dumps(report,allow_nan=False))
    print([(r['hold_ticks'],sum(r['passed']),sum(r['drops'])) for r in rows],flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,choices=(600,3000),required=True)
    p.add_argument('--radius-mm',type=float,required=True)
    p.add_argument('--frozen')
    p.add_argument('--out',required=True)
    run(p.parse_args())
