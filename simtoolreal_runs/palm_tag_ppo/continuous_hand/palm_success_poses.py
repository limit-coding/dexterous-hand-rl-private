"""Export the unbroken poses of all successful lanes in the physical palm-contact contrast."""
import argparse
import json
from pathlib import Path
import numpy as np

def extract(path, conditions=None):
    report=json.loads(path.read_text())
    with np.load(path.with_name(path.stem+'_trace.npz')) as z:
        pose,layout=z['pose'],z['layout']
        assert report['steps'] in (3000,9000)
        np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,report['steps']+1))
    ids,arms,starts=[],[],[]
    if conditions is not None:
        assert len(set(conditions))==len(conditions)
        assert set(conditions)<={r['condition'] for r in report['rows']}
    for i,row in enumerate(report['rows']):
        if conditions is None:
            if row.get('contact',row['condition']) not in ('original','palm_cube_pair_disabled'):
                continue
        elif row['condition'] not in conditions:
            continue
        good=np.flatnonzero(row['passed'])
        ids.extend(layout[i,good])
        starts.extend(good)
        arms.extend([row['condition']]*len(good))
    destination = path.with_name(path.stem+'_successful_poses.npz')
    temporary = destination.with_suffix('.partial')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, pose=pose[:,ids], arms=arms, trials=starts, seed=report['seed'])
    temporary.replace(destination)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('--conditions',nargs='+')
    a=p.parse_args()
    extract(a.path,a.conditions)
