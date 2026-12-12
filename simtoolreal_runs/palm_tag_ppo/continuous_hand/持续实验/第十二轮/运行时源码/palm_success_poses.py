"""Export the unbroken poses of all successful lanes in the physical palm-contact contrast."""
import argparse
import json
from pathlib import Path
import numpy as np

def extract(path):
    report=json.loads(path.read_text())
    with np.load(path.with_name(path.stem+'_trace.npz')) as z:
        pose,layout=z['pose'],z['layout']
        np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,3001))
    ids,arms,starts=[],[],[]
    for i,row in enumerate(report['rows']):
        if row.get('contact',row['condition']) not in ('original','palm_cube_pair_disabled'):
            continue
        good=np.flatnonzero(row['passed'])
        ids.extend(layout[i,good])
        starts.extend(good)
        arms.extend([row['condition']]*len(good))
    np.savez_compressed(path.with_name(path.stem+'_successful_poses.npz'),pose=pose[:,ids],
                        arms=arms,trials=starts,seed=report['seed'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    extract(p.parse_args().path)
