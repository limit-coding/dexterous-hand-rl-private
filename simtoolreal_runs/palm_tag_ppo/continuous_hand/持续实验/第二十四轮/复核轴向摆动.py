"""Measure alignment of the initially +X cube face during successful three-minute trials."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

folder = Path(__file__).resolve().parent
source = folder.parent/'第二十轮'
records = []
for label, seed in [('A',614839),('B',375461)]:
    stem = 'fusion_fixturelong20_'+label
    report = json.loads((source/(stem+'.json')).read_text())
    gap = json.loads((source/(stem+'_successful_poses_clearance.json')).read_text())
    with np.load(source/(stem+'_successful_poses.npz')) as z:
        assert int(z['seed']) == seed == gap['seed'] == report['seed']
        np.testing.assert_array_equal(z['arms'],gap['arms'])
        np.testing.assert_array_equal(z['trials'],gap['trials'])
        poses = z['pose']
    for row in report['rows']:
        expected = np.flatnonzero(row['passed'])
        actual = np.array(gap['trials'])[np.array(gap['arms'])==row['condition']]
        np.testing.assert_array_equal(np.sort(actual),expected)
    rows = {r['condition']:r for r in report['rows']}
    for i,(arm,trial,minimum) in enumerate(zip(gap['arms'],gap['trials'],gap['minimum_mm'],strict=True)):
        # Cube starts at identity. Keep one marked face throughout, including after handoffs.
        r = Rotation.from_quat(np.vstack([[0.,0.,0.,1.],poses[:,i,3:]]))
        delta = (r[1:]*r[:-1].inv()).as_rotvec()
        np.testing.assert_allclose(delta[:,0].sum()/(2*np.pi),rows[arm]['turns'][trial],atol=.002)
        axis = r.apply([1.,0.,0.])
        tilt = np.rad2deg(np.arctan2(np.linalg.norm(axis[:,1:],axis=1),axis[:,0]))
        item = dict(seed=seed,arm=arm,trial=trial,clear=bool(minimum>1))
        for name,a,b in [('startup',1,500),('steady',501,9000)]:
            angle = tilt[a:b+1]
            item[name] = dict(median_deg=float(np.median(angle)),p95_deg=float(np.quantile(angle,.95)),
                              max_deg=float(angle.max()),fraction_over30=float(np.mean(angle>30)))
        records.append(item)
summary = {}
for arm in sorted({r['arm'] for r in records}):
    select = [r for r in records if r['arm']==arm]
    summary[arm] = {}
    for key,subset in [('all',select),('strict_clear',[r for r in select if r['clear']]),
                       *[(str(s),[r for r in select if r['seed']==s]) for s in [614839,375461]]]:
        summary[arm][key] = dict(n=len(subset), within30_steady=sum(r['steady']['max_deg']<=30 for r in subset),
            within15_steady=sum(r['steady']['max_deg']<=15 for r in subset),
            within30_full=sum(max(r[t]['max_deg'] for t in ('startup','steady'))<=30 for r in subset),
            median_of_trial_median_deg=float(np.median([r['steady']['median_deg'] for r in subset])),
            median_of_trial_p95_deg=float(np.median([r['steady']['p95_deg'] for r in subset])))
dest = folder/'三分钟方块轴向摆动.json'
dest.write_text(json.dumps(dict(summary=summary, trials=records),indent=2,allow_nan=False))
print(json.dumps(summary))
