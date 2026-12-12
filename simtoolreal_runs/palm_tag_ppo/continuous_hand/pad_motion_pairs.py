"""Compare the same successful starts for speed, reversals and deviation from the spin axis."""
import argparse
from pathlib import Path
import json
import numpy as np
from stroke_smoothness import motion_metrics


def read(path,names):
    report=json.loads(path.read_text())
    with np.load(path.with_name(path.stem+'_successful_poses.npz')) as saved:
        pose=saved['pose']
        arms=saved['arms']
        trials=saved['trials']
        assert int(saved['seed'])==report['seed'] and len(pose)==3000
    common=np.intersect1d(trials[arms==names[0]],trials[arms==names[1]])
    result=[]
    for name in names:
        row=next(v for v in report['rows'] if v['condition']==name)
        ids=np.flatnonzero(arms==name)
        np.testing.assert_array_equal(np.sort(trials[ids]),np.flatnonzero(row['passed']))
        lookup=dict(zip(trials[ids],ids))
        lanes=[lookup[t] for t in common]
        p=pose[:,lanes]
        q=p[250:,:,3:].astype(float)
        q/=np.linalg.norm(q,axis=2,keepdims=True)
        # The deviation of the cube's local X axis from world X is independent
        # of how much it has already turned about that axis.
        tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[:,:,1]**2+q[:,:,2]**2),-1,1)))
        m=motion_metrics(p)
        m.update(tilt_p95_deg=np.quantile(tilt,.95,axis=0),within_30deg=(tilt<=30).mean(0),
                 turns=np.asarray(row['turns'])[common])
        result.append(m)
    return common,result


def compare(paths,names):
    sets=[read(p,names) for p in paths]
    rng=np.random.default_rng(749123)
    values={}
    for k in sets[0][1][0]:
        pairs=[np.stack([v[k] for v in arms],axis=1) for _,arms in sets]
        mean=np.concatenate(pairs).mean(0)
        ds=[np.diff(p,axis=1).ravel() for p in pairs]
        boot=sum(rng.choice(d,(10000,len(d))).sum(1) for d in ds)/sum(map(len,ds))
        values[k]=dict(means=mean.tolist(),paired_difference=np.diff(mean).item(),
                       ci=np.quantile(boot,[.025,.975]).tolist())
    return dict(files=[p.name for p in paths],arms=names,common_trial_ids=[x.tolist() for x,_ in sets],
                shared_passes=sum(len(x) for x,_ in sets),interval_s=[5,60],velocity_bin_s=.1,stats=values)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs=2,required=True)
    p.add_argument('output',type=Path)
    p.add_argument('reports',type=Path,nargs='+')
    a=p.parse_args()
    r=compare(a.reports,a.arms)
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False))
    print(r['shared_passes'],r['stats'])
