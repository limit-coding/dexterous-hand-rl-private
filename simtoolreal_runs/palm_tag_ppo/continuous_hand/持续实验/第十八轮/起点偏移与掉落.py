"""Freeze a release-offset model on screening data and test early drops on new seeds."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

folder=Path(__file__).resolve().parent
stem='fusion_spawnfixture18_'
model_file=folder/'起点敏感性冻结模型.json'
features=['intercept','x','y','z','sin','cos']
subsets={'constant':[0], 'position':[0,1,2,3],'phase':[0,4,5],'position_phase':list(range(6))}

def read(path):
    return json.loads(path.read_text())

def matrix(initial,phase):
    with np.load(initial) as z:
        xyz=z['jitter_m']/.0005
    radians=2*np.pi*np.asarray(phase)
    return np.column_stack((np.ones(len(xyz)),xyz,np.sin(radians),np.cos(radians)))

def fit(x,y):
    def objective(w):
        logits=x@w
        penalty=w.copy()
        penalty[0]=0
        value=np.logaddexp(0,logits).sum()-y@logits+np.dot(penalty,penalty)
        grad=x.T@(expit(logits)-y)+2*penalty
        return value,grad
    opt=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    assert opt.success
    return opt.x.tolist()

def freeze():
    report=folder/(stem+'select.json')
    d=read(report)
    assert d['seed']==476158 and d['n']==160 and d['steps']==1000
    assert max(d['ranking'][1:], key=lambda v:v['score'])['placement']==1
    row=next(r for r in d['rows'] if r['condition']=='free_1')
    x=matrix(folder/(stem+'select_initial.npz'),d['phase'])
    y=np.array(row['drops'],int)
    state=dict(training_seed=d['seed'],training_file_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
               outcome='first drop by 20 seconds',inputs=features,position_scale_mm=.5,shift_mm=row['shift_mm'],
               holdout_seeds=[758246,294671,964832,618273],n=len(y),drops=int(y.sum()),
               weights={key:fit(x[:,idx],y) for key,idx in subsets.items()})
    if model_file.exists():
        assert read(model_file)==state
    else:
        model_file.write_text(json.dumps(state,indent=2))
    return state

def assess(label,seed):
    initial=folder/(stem+label+'_initial.npz')
    window=folder/(stem+label+'_60s.json')
    timed=folder/(stem+label+'_first_stroke.json')
    if timed.exists():
        d=read(timed)
        ticks=np.asarray(next(r for r in d['rows'] if r['condition']=='free_1')['first_drop_tick'])
    elif window.exists():
        d=read(window)
        arm=next(i for i,a in enumerate(d['arms']) if a[0]=='free_1')
        ticks=np.asarray(d['first_drop'])[d['layout'][arm]]
    else:
        return None
    assert d['seed']==seed and np.isin(ticks,[-1]).sum()+(ticks>0).sum()==len(ticks)
    with np.load(initial) as s:
        assert int(s['seed'])==seed
        np.testing.assert_allclose(s['offset_xyz_mm'][1],[-.6,6.6,5.1])
    phase=np.random.default_rng(np.random.SeedSequence([seed,296])).random(len(ticks))
    report=folder/(stem+label+'.json')
    if report.exists():
        np.testing.assert_array_equal(phase,read(report)['phase'])
    return matrix(initial,phase),((ticks>0)&(ticks<=1000)).astype(int)

def evaluate(state):
    data={}
    for label,seed in zip(['A','B','longA','longB'],state['holdout_seeds']):
        pair=assess(label,seed)
        if pair is not None:
            data[str(seed)]=pair
    if not data:
        return
    rng=np.random.default_rng(834563)
    differences=[]
    for seed,(x,y) in data.items():
        base=expit(x[:,subsets['phase']]@state['weights']['phase'])
        combined=expit(x@state['weights']['position_phase'])
        gain=(base-y)**2-(combined-y)**2
        # Positive Brier-score gain means position adds out-of-sample information.
        differences.append(gain)
    rows=[]
    for (seed,(x,y)),gain in zip(data.items(),differences):
        weights=np.asarray(state['weights']['position_phase'])
        projection=x[:,1:4]@weights[1:4]
        risk=np.argsort(projection)
        q=len(y)//4
        rows.append(dict(seed=int(seed),n=len(y),dropped=int(y.sum()),added_position_brier_gain=float(gain.mean()),
                         quartile_n=q,lower_risk_drops=int(y[risk[:q]].sum()),higher_risk_drops=int(y[risk[-q:]].sum())))
    boot=sum(rng.choice(v,(10000,len(v))).sum(1) for v in differences)/sum(map(len,differences))
    result=dict(model_sha256=hashlib.sha256(model_file.read_bytes()).hexdigest(),outcome=state['outcome'],
                complete=len(data)==4,rows=rows,added_position_brier_gain=float(np.concatenate(differences).mean()),
                paired_ci95=np.quantile(boot,[.025,.975]).tolist())
    dest=folder/'起点敏感性独立复核.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(dest)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--freeze',action='store_true')
    a=p.parse_args()
    if a.freeze:
        print(freeze())
    else:
        evaluate(read(model_file))
