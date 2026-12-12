"""Optimize a bounded change to the first strokes using settled encoder and tactile readings."""
import argparse
import json

from common import here, np, torch
from grasp_height_estimate import predict
from matched_handoff import compare
from train_grasp_transition import GraspTransition


def run(args):
    root = here / 'run'
    library = json.loads((root/'entry_library8.json').read_text())
    base = np.asarray(library['weights'][library['names'].index('sixth')])
    spec = json.loads((root/'grasp_height_model9.json').read_text())
    sensor_model = spec['models']['fusion'][0]['data']
    weights_rng, shuffle_rng = [np.random.default_rng(k) for k in np.random.SeedSequence([args.seed,549]).spawn(2)]
    prior = None if args.previous is None else json.loads((root/args.previous).read_text())['ranking']
    if args.mode == 'train':
        elite = np.zeros((1,8)) if prior is None else np.array([r['delta'] for r in prior[:4]])
        scale = np.full(8,.035) if prior is None else np.maximum(.014,elite.std(0))
        draws = np.clip(weights_rng.normal(elite.mean(0),scale,(args.population-2,8)),-.065,.065)
        candidates = [np.zeros(8), elite[0] if prior is not None else np.clip(-draws[0],-.065,.065), *draws]
    elif args.mode == 'select':
        candidates = [np.zeros(8), *[np.asarray(r['delta']) for r in prior if any(r['delta'])][:4]]
    else:
        frozen = next(np.asarray(r['delta']) for r in prior if any(r['delta']))
        candidates = [np.zeros(8),frozen,frozen,frozen]
    kinds = (['original','estimated','shuffled','constant'] if args.mode=='validate'
             else ['original'] + ['estimated']*(len(candidates)-1))
    gates, heights = [], []
    def make_policy(params,device,layout):
        frames = []
        t = 0
        ctrl = GraspTransition(params,device,np.tile(base,(len(params),1)))
        def policy(obs):
            nonlocal t
            if t in (5,10,15,20,25,30):
                frames.append(obs[:,-1].cpu().numpy())
            if t == 30:
                history = np.stack(frames,axis=1).astype(float)
                enc = history[:,:,:7]
                error = (history[:,:,7:14]-enc)*.5
                x = np.concatenate([enc,error,history[:,:,-5:]],axis=2).reshape(len(obs),-1)
                height = predict(x,sensor_model).ravel()
                gate = np.clip((-.25-height)/1.5,0.,1.)
                w = np.tile(base,(len(obs),1))
                for ids,kind,delta in zip(layout,kinds,candidates):
                    g = gate[ids].copy()
                    if kind=='shuffled':
                        g = shuffle_rng.permutation(g)
                    if kind=='constant':
                        g.fill(args.mean_gate)
                    heights.append(height[ids].tolist())
                    gates.append(g.tolist())
                    w[ids] = np.clip(base + g[:,None]*delta,-.10,.10)
                ctrl.w = torch.as_tensor(w,device=device,dtype=torch.float32)
            act = torch.zeros((len(obs),7),device=device) if t<30 else ctrl(obs)
            t += 1
            return act
        return policy
    args.radius_mm = 3.
    rows = compare(args,[0]*len(candidates),batched_policy=make_policy)
    ranking = []
    for row,kind,delta,g,h in zip(rows,kinds,candidates,gates,heights):
        utility = np.asarray(row['passed'],float)-.35*np.asarray(row['drops'],float)
        # Rank on all starts. Position labels never enter controller or training score.
        item = dict(delta=np.asarray(delta).tolist(),kind=kind,score=float(utility.mean()),
                    gate=g,estimated_height_mm=h,**row)
        item['hold_ticks'] = 30
        ranking.append(item)
    if args.mode!='validate':
        ranking.sort(key=lambda r:r['score'],reverse=True)
    report = dict(seed=args.seed,n=args.n,steps=args.steps,mode=args.mode,previous=args.previous,
                  base=base.tolist(),ranking=ranking)
    (root/(args.out+'.json')).write_text(json.dumps(report,allow_nan=False))
    print([(r['kind'],sum(r['passed']),sum(r['drops']),round(r['score'],3)) for r in ranking],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,choices=(300,600,3000),required=True)
    p.add_argument('--mode',choices=('train','select','validate'),required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--previous')
    p.add_argument('--population',type=int,default=14)
    p.add_argument('--mean-gate',type=float)
    opts=p.parse_args()
    if opts.mode=='validate' and opts.mean_gate is None:
        p.error('validation needs a fixed gate mean from the training cohort')
    run(opts)
