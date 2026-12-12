"""Compare frozen cycle settings using matched starting points and full 50 Hz geometry."""
import argparse
import json
from pathlib import Path
import numpy as np
from stroke_smoothness import motion_metrics


def trace_metrics(path):
    report=json.loads(path.read_text())
    assert report['steps']==3000 and [r['condition'] for r in report['rows']]==['cycle_0','cycle_1']
    rows=report['rows']
    shared=np.all([r['passed'] for r in rows],axis=0)
    with np.load(path.with_name(path.stem+'_trace.npz')) as f:
        pose,layout=f['pose'],f['layout']
    ids=np.flatnonzero(shared)
    metrics=[]
    for arm,r in enumerate(rows):
        p=pose[:,layout[arm,ids]]
        values=motion_metrics(p)
        values['worst_2s_deg']=np.asarray(r['min2'])[ids]
        values['net_turns']=np.asarray(r['turns'])[ids]
        metrics.append({k:v.tolist() for k,v in values.items()})
    result=dict(seed=report['seed'],n=report['n'],ids=ids.tolist(),shared=len(ids),motion=metrics)
    path.with_name(path.stem+'_shared_motion.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(report['seed'],len(ids))


def pool(paths):
    rng=np.random.default_rng(618378)
    counts=np.zeros((2,4),int)
    motion=[]
    gap_differences=[]
    seeds=[]
    for path in paths:
        raw=json.loads(path.read_text())
        gap=json.loads(path.with_name(path.stem+'_successful_poses_clearance.json').read_text())
        m=json.loads(path.with_name(path.stem+'_shared_motion.json').read_text())
        assert raw['seed']==gap['seed']==m['seed']
        seeds.append(raw['seed'])
        motion.append(m['motion'])
        clear=[]
        for i,row in enumerate(raw['rows']):
            good=np.asarray(row['passed'])
            mask=np.asarray(gap['arms'])==row['condition']
            ids=np.array(gap['trials'])[mask]
            np.testing.assert_array_equal(np.sort(ids),np.flatnonzero(good))
            smallest=np.full(len(good),np.nan)
            smallest[ids]=np.asarray(gap['minimum_mm'])[mask]
            clear.append(smallest>1.)
            counts[i]+=[good.sum(),np.sum(smallest>0),np.sum(smallest>1),np.sum(smallest< -1)]
        gap_differences.append(clear[1].astype(int)-clear[0].astype(int))
    def boot(x):
        samples=sum(rng.choice(d,(12000,len(d))).sum(1) for d in x)/sum(map(len,x))
        return np.quantile(samples,[.025,.975]).tolist()
    stats={}
    for key in motion[0][0]:
        base=[np.asarray(m[0][key]) for m in motion]
        trained=[np.asarray(m[1][key]) for m in motion]
        change=[b-a for a,b in zip(base,trained)]
        stats[key]=dict(original=float(np.concatenate(base).mean()),trained=float(np.concatenate(trained).mean()),
                        difference=float(np.concatenate(change).mean()),ci=boot(change))
    return dict(seeds=seeds,n=sum(map(len,gap_differences)),
                columns=['passed','positive_clearance','clearance_over_1mm','overlap_over_1mm'],
                counts=counts.tolist(),gap_difference=float(np.concatenate(gap_differences).mean()),gap_ci=boot(gap_differences),
                shared=sum(len(m[0]['net_turns']) for m in motion),motion=stats)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('paths',type=Path,nargs='+')
    p.add_argument('--pooled-output',type=Path)
    a=p.parse_args()
    if a.pooled_output:
        result=pool(a.paths)
        a.pooled_output.write_text(json.dumps(result,indent=2,allow_nan=False))
        print(result)
    else:
        for path in a.paths:
            trace_metrics(path)
