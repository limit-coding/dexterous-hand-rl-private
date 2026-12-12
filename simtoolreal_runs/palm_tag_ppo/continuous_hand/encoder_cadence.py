"""Extract measured encoder refresh times and map them causally onto the simulation clock."""
import hashlib
import json
from pathlib import Path

import numpy as np


def extract(folder):
    result = {}
    for name, stem in [('original','baseline'),('smooth','smooth-no-config')]:
        path = folder / (stem + '.jsonl')
        raw = path.read_bytes()
        frames = []
        for line in raw.splitlines():
            row = json.loads(line)
            h = row['hand']
            assert row['control']['active'] and h['connected'] and h['motor_only'] and not h['joint_error']
            assert len(h['joints_degrees']) == 15
            if not frames or frames[-1][0] != h['sequence']:
                frames.append((h['sequence'], h['timestamp']))
        # The first state may predate motion. Keep only intervals between two subsequent fresh frames.
        seq, stamp = np.asarray(frames[1:]).T
        np.testing.assert_array_equal(np.diff(seq), 1)
        dt = np.diff(stamp)
        assert min(dt) > 0
        result[name] = dict(path=path.name,sha256=hashlib.sha256(raw).hexdigest(),
                            dt_s=dt.tolist(),hz=1/dt.mean(),interval_ms_p50_p95_max=(1000*np.quantile(dt,[.5,.95,1])).tolist())
    return result


def acquisition_ticks(dt, phase, steps):
    """Last available physical state tick, rounded down to prevent future leakage."""
    dt = np.asarray(dt)
    cycle = dt.sum()
    assert np.all(dt>0) and np.all((phase>=0)&(phase<1))
    boundaries = np.r_[0.,np.cumsum(dt)]
    now = np.arange(steps)[:,None] * .02
    shifted = now + phase*cycle
    pos = shifted % cycle
    event = np.searchsorted(boundaries,pos,side='right')-1
    latest = now - (pos-boundaries[event])
    indices = np.maximum(0,np.floor(latest/.02+1.e-9).astype(int))
    assert np.all(indices<=np.arange(steps)[:,None]) and np.all(np.diff(indices,axis=0)>=0)
    return indices


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    a=parser.parse_args()
    data=extract(a.folder)
    a.out.write_text(json.dumps(data,indent=2))
    print({k:(len(v['dt_s']),v['hz'],v['interval_ms_p50_p95_max']) for k,v in data.items()})
