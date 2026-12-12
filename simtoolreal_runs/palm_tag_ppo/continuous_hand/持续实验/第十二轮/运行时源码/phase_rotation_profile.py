"""Locate recurring forward and backward cube motion in the frozen finger cycle."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

N_BINS = 12


def profile(report, params):
    source = json.loads(report.read_text())
    main = json.loads(report.with_name(report.name.replace('_180s.json','.json')).read_text())
    assert source['seconds'] == 180 and source['seed'] == main['seed']
    i = [x[0] for x in source['arms']].index('optimized_read_write_entry')
    ok = np.asarray(source['minutes'][-1]['cumulative_passed'])
    subset = np.asarray(source['layout'][i])
    subset = subset[ok[subset]]
    with np.load(report.with_name(report.name.replace('_180s.json','_trace.npz'))) as f:
        pose = f['pose'][:,subset,3:]
    # Replicate float32 phase accumulator used by the policy from the first steady stroke.
    p = np.array(params,dtype=np.float32)
    p[7:9] += main['frozen_entry']
    phase = p[8]
    dt = np.float32(.02)*p[0]
    phases = []
    for t in range(len(pose)):
        phases.append(float(phase%1.))
        if t>=30 and (t-30)*.02 >= p[7]:
            phase += dt
    state = Rotation.from_quat(pose[249:].reshape(-1,4))
    n = len(subset)
    velocity = np.rad2deg((state[n:]*state[:-n].inv()).as_rotvec()[:,0].reshape(-1,n))/.02
    steps = np.arange(250,len(pose))
    bins = np.floor(np.mod(phases[250:],1.)*N_BINS).astype(int)
    rows = []
    for b in range(N_BINS):
        select = bins==b
        x = velocity[select]
        trial = x.mean(0)
        rows.append(dict(phase_start=b/N_BINS,net_deg_s=float(trial.mean()),negative_fraction=float((x<0).mean()),
                         individual_means=trial.tolist(),per_minute_deg_s=[float(velocity[select&(steps//3000==m)].mean()) for m in range(3)]))
    result = dict(seed=main['seed'],radius_mm=main['radius_mm'],passed=n,period_s=1/float(p[0]),rows=rows)
    report.with_name(report.stem+'_phase.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(n,[round(s['net_deg_s']) for s in rows])


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('paths',nargs='+',type=Path)
    a=p.parse_args()
    for path in a.paths:
        profile(path,json.loads((path.parent/'rhythm_a7.json').read_text())[0]['params'])
