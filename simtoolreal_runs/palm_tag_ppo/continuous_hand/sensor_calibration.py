"""Compare persistent encoder and tactile calibration offsets in the frozen fused policy."""
import argparse
import json
from common import here, np, torch
from matched_handoff import compare
from train_grasp_transition import GraspTransition


CONDITIONS=('clean','encoder_offset','tactile_gain','both')


def run(args):
    root=here/'run'
    weights=json.loads((root/'entry_library8.json').read_text())['weights'][1]
    rng=np.random.default_rng(np.random.SeedSequence([args.seed,724]))
    offsets=rng.uniform(-.005,.005,(args.n,7)).astype(np.float32)
    gains=rng.uniform(.8,1.2,(args.n,5)).astype(np.float32)
    samples=[]

    def policy(params,device,layout):
        enc_lanes=torch.as_tensor(layout[[1,3]].reshape(-1),device=device)
        touch_lanes=torch.as_tensor(layout[[2,3]].reshape(-1),device=device)
        # Encoder feature range is [-1,+1] for one full channel travel.
        enc=torch.as_tensor(np.tile(2*offsets,(2,1)),device=device)[:,None,:]
        gain=torch.as_tensor(np.tile(gains,(2,1)),device=device)[:,None,:]
        ctrl=GraspTransition(params,device,np.tile(weights,(len(params),1)))
        tick=0

        def action(raw):
            nonlocal tick
            h=raw.clone()
            h[enc_lanes,:,:7]=(h[enc_lanes,:,:7]+enc).clamp(-1.,1.)
            h[touch_lanes,:,-5:]=(raw[touch_lanes,:,-5:].expm1()*gain).clamp(0.,20.).log1p()
            if tick in (30,80,249,1499,2999):
                base=raw.cpu().numpy()
                sent=h.cpu().numpy()
                for i,lanes in enumerate(layout):
                    expect=base[lanes].copy()
                    if i in (1,3):
                        expect[:,:,:7]=np.clip(expect[:,:,:7]+2*offsets[:,None],-1.,1.)
                    if i in (2,3):
                        expect[:,:,-5:]=np.log1p(np.clip(np.expm1(expect[:,:,-5:])*gains[:,None],0.,20.))
                    np.testing.assert_allclose(sent[lanes],expect,atol=2e-6,rtol=1e-6)
                samples.append(tick)
            tick+=1
            if tick<=30:
                return torch.zeros((len(h),7),device=device)
            return ctrl(h)
        return action

    args.steps=3000
    rows=compare(args,[0]*len(CONDITIONS),batched_policy=policy)
    for name,row in zip(CONDITIONS,rows):
        row.update(condition=name,hold_ticks=30)
    assert samples==[30,80,249,1499,2999]
    result=dict(seed=args.seed,n=args.n,radius_mm=args.radius_mm,rows=rows,weights=weights,
                encoder_fraction=offsets.tolist(),tactile_gain=gains.tolist(),audited_ticks=samples)
    (root/(args.out+'.json')).write_text(json.dumps(result,allow_nan=False))
    print([(r['condition'],sum(r['passed']),sum(r['drops'])) for r in rows],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--radius-mm',type=float,required=True)
    p.add_argument('--out',required=True)
    run(p.parse_args())
