"""Decompose the first 2-s continuity loss and matched at-risk windows on a 100-ms grid."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.spatial.transform import Rotation

here = Path(__file__).resolve().parent
rounds = here.parents[1]
names = ['nominal', 'zero', 'both080', 'both120']
specs = {'original': [('第三十二轮', f'fusion_highmu32_{lab}', seed) for lab, seed in zip('AB', [483296,947531])]}
for prefix in ('tight','wide'):
    specs[prefix] = [('第三十三轮', f'fusion_fixturemu33_{lab}_{prefix}', seed) for lab, seed in zip('AB',[836194,275963])]


def decompose(cum, end):
    edge = np.arange(end - 100, end + 1, 5)
    chunks = np.diff(cum[edge], axis=0)
    positive = chunks.clip(min=0).sum(0)
    negative = (-chunks.clip(max=0)).sum(0)
    np.testing.assert_allclose(positive-negative, cum[end]-cum[end-100], atol=1e-8)
    return dict(forward=positive, reverse=negative, net=positive-negative,
                reverse_over1=(chunks < -1.).sum(0), forward_over1=(chunks > 1.).sum(0))


def measure(folder, stem, seed):
    base = rounds/folder
    raw = json.loads((base/(stem+'.json')).read_text())
    gate = json.loads((base/(stem+'_gates.json')).read_text())
    assert raw['seed']==gate['seed']==seed and raw['steps']==3000
    arc = (rounds/'第三十三轮/近掌慢转信号复核' if 'highmu32' in stem else here)/(stem+'_trace.npz')
    with np.load(arc) as z, np.load(base/(stem+'_initial.npz')) as init:
        np.testing.assert_array_equal(z['pose_ticks'], np.arange(1,3001))
        layout, initial = z['layout'], init['pose']
        np.testing.assert_array_equal(layout, init['layout'])
        poses = z['pose'][:500]
    output = {}
    for arm,(name,row,g) in enumerate(zip(names,raw['rows'],gate['rows'])):
        assert row['condition']==g['condition']==name
        n = raw['n']
        q = np.concatenate([initial[arm,None,:,3:],poses[:,layout[arm],3:]],axis=0)
        rot = Rotation.from_quat(q.reshape(-1,4))
        delta = np.rad2deg((rot[n:] * rot[:-n].inv()).as_rotvec()[:,0]).reshape(500,n)
        cum = np.vstack([np.zeros(n), delta.cumsum(0)])
        windows = cum[100:]-cum[:-100]
        slow,drop = [np.asarray(g[k]) for k in ('first_slow_end_tick','first_drop_tick')]
        bad = windows < 15
        np.testing.assert_array_equal(np.where(bad.any(0),100+bad.argmax(0),501), np.minimum(slow,501))
        events = []
        for j in np.flatnonzero((slow>210)&(slow<=500)&(drop>slow)):
            end=slow[j]
            keep=(slow>end)&(drop>end)
            assert keep.any()
            event=dict(trial=int(j),time_s=float(end/50),seed=seed,matched_at_risk=int(keep.sum()))
            for lag in (0,25):
                metrics=decompose(cum,end-lag)
                event[str(lag)]={k:[float(v[j]),float(np.median(v[keep]))] for k,v in metrics.items()}
            events.append(event)
        output[name]=events
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('setting',choices=specs)
    p.add_argument('--batches',type=int,choices=(1,2),default=2)
    a=p.parse_args()
    detail=[measure(*spec) for spec in specs[a.setting][:a.batches]]
    summary={}
    for name in names:
        events=[r for b in detail for r in b[name]]
        summary[name]=dict(events=len(events), by_batch=[len(b[name]) for b in detail],
                           forward_covers_gate=sum(e['0']['forward'][0]>=15 for e in events))
        for lag in ('0','25'):
            summary[name][lag]={k:np.median([r[lag][k] for r in events],axis=0).tolist() for k in events[0][lag]}
    (here/f'{a.setting}_{a.batches}.json').write_text(json.dumps(dict(summary=summary,detail=detail),indent=2,allow_nan=False))
    print(json.dumps(summary))
