"""Recompute the short-screen score and slow-progress labels from the saved poses."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def verify(path, fall_path):
    data=json.loads(path.read_text())
    groups=np.asarray(data['group'])
    fall_model=json.loads(fall_path.read_text())['models']['fusion']['model']
    low_risk=np.asarray(data['live_at_decision']) & (np.asarray(data['fall_risk']) < fall_model['threshold'])
    center=np.asarray(json.loads((Path(__file__).resolve().parents[3]/'simtoolreal/assets/gmh15/control.json').read_text())['cube_position'])
    with np.load(path.with_name(path.stem+'_trace.npz')) as trace:
        pose=trace['pose']
    tick,n,dim=pose.shape
    assert tick==300 and dim==7
    escaped=(np.linalg.norm(pose[:,:,:3]-center,axis=2)>.11) | (pose[:,:,2]<.18)
    drops=np.where(escaped.any(0),escaped.argmax(0)+1,-1)
    np.testing.assert_array_equal(drops,data['drop_tick'])
    rotation=Rotation.from_quat(np.concatenate((np.tile([0.,0.,0.,1.],(1,n,1)),pose[:,:,3:])).reshape(-1,4))
    dx=(rotation[n:]*rotation[:-n].inv()).as_rotvec().reshape(tick,n,3)[:,:,0]
    cum=np.vstack([np.zeros(n),np.cumsum(np.rad2deg(dx),axis=0)])
    window=cum[100:]-cum[:-100]
    actual=(drops<0) & np.isfinite(pose).all(axis=(0,2)) & (window.min(0)>=15.) & (cum[-1]>=.6*360.)
    np.testing.assert_array_equal(actual,data['passed'])
    slow4=(window[:101].min(0)<15.) & ((drops<0)|(drops>200)) & np.isfinite(pose[:200]).all(axis=(0,2))
    # Compare only untreated observations; assignment within the warned group was randomized.
    untreated=[(label,keep,int((slow4 & keep).sum())) for label,keep in
               [('no_slow_warning',low_risk&(groups<0)),('slow_warning',groups==0)]]
    result=dict(seed=data['seed'],verified_starts=n,slow_by_4s_in_untreated=[
        dict(condition=label,n=int(keep.sum()),events=count) for label,keep,count in untreated])
    path.with_name(path.stem+'_audit.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    p.add_argument('fall_model',type=Path)
    args=p.parse_args()
    verify(args.report,args.fall_model)
