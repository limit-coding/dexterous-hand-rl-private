"""Evaluate the PPO residual response to tactile packets on exactly the same state and action history."""
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import torch

here=Path(__file__).resolve().parent
rounds=here.parents[1]
sys.path.insert(0,str(rounds.parent))
from residual_ppo import Policy,LIMIT
src=rounds/'第三十四轮'
data=src/'手感估计净转角'
warm=rounds/'第十八轮/fusion_spawnppo18_iter12.pt'
cols=[14,15,16,17,18,26,27,28,29,30]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def actor(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    m=Policy().eval()
    m.load_state_dict(ck['model'])
    return m.actor

@torch.no_grad()
def compute(paths):
    torch.set_num_threads(1)
    assert sha(warm)=='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
    nets={k:actor(p) for k,p in paths.items()}
    result={}
    seed_rows=[]
    for lab,seed in zip('CD',(824639,573961)):
        n=128
        with np.load(data/f'fusion_earlyangle34_{lab}_hand.npz') as z:
            assert int(z['seed'])==seed
            ticks=z['ticks']
            raw=torch.from_numpy(z['x'][:,2*n:])
            end=z['end'][2*n:]
        paired=np.random.default_rng(np.random.SeedSequence([seed,493864])).permutation(n).reshape(-1,2)
        mate=np.empty(n,dtype=int)
        mate[paired[:,0]]=paired[:,1];mate[paired[:,1]]=paired[:,0]
        # Retrace the logged next-step residual memory before modifying any inputs.
        normal=nets['warm'](raw[:-1]).tanh()
        torch.testing.assert_close(normal,raw[1:,:,34:37],atol=2.e-6,rtol=1.e-5)
        rows,ids=np.nonzero((ticks[:,None]>=210)&(ticks[:,None]<500)&((end<0)|(ticks[:,None]<end[None,:])))
        x=raw[rows,ids]
        other=x.clone()
        other[:,cols]=raw[rows,mate[ids]][:,cols]
        torch.testing.assert_close(other[:,:14],x[:,:14])
        torch.testing.assert_close(other[:,31:],x[:,31:])
        decisions=(ticks[rows]-30)//5
        alpha=torch.from_numpy(np.clip(np.minimum((decisions-35)/5,(94-decisions)/5),0,1).astype(np.float32))[:,None]
        warm_a=nets['warm'](x).tanh()
        warm_b=nets['warm'](other).tanh()
        stats={}
        for k,v in nets.items():
            a=torch.lerp(warm_a,v(x).tanh(),alpha)
            b=torch.lerp(warm_b,v(other).tanh(),alpha)
            amplitude=((a-b).abs().amax(1)*LIMIT*100).numpy()
            stat=[dict(n=int(sum(ids==i)),mean_pct=float(amplitude[ids==i].mean())) if np.any(ids==i) else None for i in range(n)]
            stats[k]=dict(by_trial=stat,p95_window_pct=float(np.percentile(amplitude,95)),mean_window_pct=float(amplitude.mean()))
        seed_rows.append(dict(seed=seed,stats=stats,pairs=paired.tolist(),eligible_windows=len(rows)))
    for k in paths:
        vals=[v['mean_pct'] for seed in seed_rows for v in seed['stats'][k]['by_trial'] if v]
        result[k]=dict(eligible_starts=len(vals),mean_pct=float(np.mean(vals)),by_seed_p95_window_pct=[v['stats'][k]['p95_window_pct'] for v in seed_rows])
    return dict(units='percent normalized full motor travel; max across 3 PPO channels BEFORE final actuator clipping',
                hashes={k:sha(p) for k,p in paths.items()},results=result,seeds=seed_rows)

if __name__=='__main__':
    paths={'warm':warm}
    if '--candidate' in sys.argv:
        for name in ['ordinary','recovery']:
            paths[name]=src/f'fusion_handoff34_{name}_iter06.pt'
            assert torch.load(paths[name],map_location='cpu',weights_only=True)['iteration']==6
    values=compute(paths)
    filename='原策略的触觉响应.json' if len(paths)==1 else '换指训练后的触觉响应.json'
    (here/filename).write_text(json.dumps(values,indent=2,allow_nan=False))
    print(values['results'])
