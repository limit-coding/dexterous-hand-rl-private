"""Score clearance and fingertip handoffs against the complete palm CAD geometry."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clearance import distances, make_scene

def has_handoff(gap, angle, force):
    # At least 40 ms released; the same other digit stays loaded through recontact.
    on = force > .05
    for finger in range(on.shape[1]):
        changes = np.diff(on[:,finger].astype(int))
        releases = np.flatnonzero(changes == -1) + 1
        returns = np.flatnonzero(changes == 1) + 1
        other = np.delete(on,finger,axis=1)
        for a in releases:
            i = np.searchsorted(returns,a)
            if i == len(returns):
                break
            b = returns[i]
            if b-a < 2:
                continue
            span = slice(a-1,b+1)
            if (gap[span].min()>=2 and other[span].all(axis=0).any()
                    and angle[b]-angle[a-1]>=np.deg2rad(2)):
                return True
    return False

def score(path):
    z = np.load(path)
    scene = make_scene()
    raw, angle, force, fails, acc = (z[k] for k in ('poses','angle','force','failed','accel2'))
    n = int(z['trials'])
    result = []
    for i,name in enumerate(z['models']):
        rows = []
        for lane in range(i*n,(i+1)*n):
            bad = np.flatnonzero(fails[:,lane])
            end = bad[0] if len(bad) else len(raw)
            alive = end == len(raw)
            x = raw[:end,lane]
            c = np.r_[0,np.cumsum(angle[:end,lane],dtype=float)]
            seconds = len(raw)/50
            spin = bool(alive and c[-1]>=seconds/10 * (2*np.pi)
                        and (c[100:]-c[:-100]).min()>=np.deg2rad(15)
                        and (seconds<60 or c[-1]-c[-501]>=2*np.pi))
            gap_share, median, event = 0., None, False
            if end > 50:
                x = x[50:]
                quat = Rotation.from_matrix(x[:,3:].reshape(-1,3,3)).as_quat()
                gap = distances(np.c_[x[:,:3],quat[:,[3,0,1,2]]], scene)
                gap_share = (gap>=2).mean()
                median = float(np.median(gap))
                event = has_handoff(gap, c[51:], force[50:end,lane])
            rows.append(dict(alive=alive, spin=spin, event=bool(event and alive),
                             passed=bool(spin and gap_share>=.8 and event), median=median,
                             share=gap_share, turns=c[-1]/(2*np.pi),
                             accel=float(np.sqrt(acc[50:end,lane].mean())) if end>50 else None))
        def med(key):
            v = [r[key] for r in rows if r['alive'] and r[key] is not None]
            return float(np.median(v)) if v else None
        result.append(dict(model=str(name), n=n,
                           **{key:int(sum(r[key] for r in rows)) for key in ('alive','spin','event','passed')},
                           gap_mm_alive=med('median'), gap_share_alive=med('share'),
                           turns_alive=med('turns'), accel_rms_alive=med('accel'),
                           pass_ids=[j for j,row in enumerate(rows) if row['passed']]))
    report=dict(seed=int(z['seed']),seconds=len(raw)/50,eval_s=float(z['eval_s']),rows=result)
    path.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
if __name__ == '__main__':
    score(Path(sys.argv[1]))
