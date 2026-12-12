"""Export pre-terminal trajectories of all matched starts for the two scan policies."""
import argparse
import json
from pathlib import Path
import numpy as np

def export(path):
    r=json.loads(path.read_text())
    timing=json.loads(path.with_name(path.stem+'_first_loss.json').read_text())
    assert r['seed']==timing['seed']
    with np.load(path.with_name(path.stem+'_trace.npz')) as z:
        poses,layout=z['pose'],z['layout']
        np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,3001))
    selected=['ppo_0_warp_1_scan','ppo_20_warp_1_scan']
    lengths=[]
    passed=[]
    dropped=[]
    rows=[]
    n=r['n']
    for name in selected:
        i=next(i for i,v in enumerate(r['rows']) if v['condition']==name)
        x=r['rows'][i]
        t=timing['rows'][i]
        assert t['condition']==name and not any(x['invalid'])
        drop=np.asarray(t['drop_tick'])
        np.testing.assert_array_equal(drop>=0,x['drops'])
        # End before the step identified as the physical drop.
        lengths.extend(np.where(drop<0,3000,drop-1))
        passed.extend(x['passed'])
        dropped.extend(x['drops'])
        rows.extend(layout[i])
    np.savez_compressed(path.with_name(path.stem+'_preterminal.npz'),pose=poses[:,rows],
                        steps=lengths,dropped=dropped,passed=passed,arms=np.repeat(selected,n),
                        trials=np.tile(np.arange(n),len(selected)),seed=r['seed'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('reports',nargs='+',type=Path)
    for report in p.parse_args().reports:
        export(report)
