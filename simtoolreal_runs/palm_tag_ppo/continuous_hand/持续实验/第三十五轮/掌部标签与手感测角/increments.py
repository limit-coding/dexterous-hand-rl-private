"""Frozen readout of the past 100 ms of signed +X motion from the current, already-delivered hand history."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

here=Path(__file__).resolve().parent
trainfile=here.parents[1]/'第二十九轮/fusion_sense29_fit_hand.npz'
model=here/'百毫秒增量权重.npz'
import hashlib
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def design(x,rows,lanes):
    h=x[rows,lanes]
    phase=np.arctan2(h[:,31],h[:,32])
    c=list(range(31))+list(range(34,37))
    a=x[:,:,c]
    return np.column_stack([np.sin(phase),np.cos(phase),np.sin(2*phase),np.cos(2*phase),
        h[:,33],a[rows,lanes],a[rows-1,lanes],np.mean(a[rows[:,None]-np.arange(2,5),lanes[:,None]],axis=1)])

def features(v,w,phase):
    return np.column_stack([np.ones(len(v)),v,np.sqrt(2.)*np.cos(v@w+phase)])

def freeze():
    manifest=here/'增量冻结记录.json'
    if not manifest.exists():
        with np.load(trainfile) as z:
            assert int(z['seed'])==639281
            x,ticks,q,end=z['x'],z['ticks'],z['pose'][:,:,3:],z['end']
        n=q.shape[1]
        rot=Rotation.from_quat(q.reshape(-1,4))
        dx=np.rad2deg((rot[n:]*rot[:-n].inv()).as_rotvec()[:,0]).reshape(649,n)
        cum=np.concatenate([np.zeros((1,n)),dx.cumsum(0)])
        rows,lanes=np.nonzero((ticks[:,None]>=110)&(ticks[:,None]<=500)&((end<0)|(ticks[:,None]<end[None,:])))
        # Pose index zero is the post-integration state at tick 1.
        y=cum[ticks[rows]-1,lanes]-cum[ticks[rows]-6,lanes]
        weights=1/np.bincount(lanes)[lanes]
        weights/=weights.sum()
        raw=design(x,rows,lanes)
        mean=np.average(raw,axis=0,weights=weights)
        sd=np.sqrt(np.average((raw-mean)**2,axis=0,weights=weights)).clip(.01)
        z=((raw-mean)/sd).clip(-6,6)
        rng=np.random.default_rng(745123)
        w=rng.normal(size=(z.shape[1],384))/np.sqrt(z.shape[1])
        phase=rng.uniform(0,2*np.pi,384)
        a=features(z,w,phase)
        deg=.02*np.eye(a.shape[1]);deg[0,0]=0
        beta=np.linalg.solve((a.T*weights)@a+deg,(a.T*weights)@y)
        np.savez_compressed(model,mean=mean,sd=sd,w=w,phase=phase,beta=beta)
        manifest.write_text(json.dumps(dict(train_sha=sha(trainfile),model_sha=sha(model),script_sha=sha(Path(__file__)),
            n=len(y),seed=639281,period=[2.2,10.0],max_camera_gap_s=.3),indent=2))
    rec=json.loads(manifest.read_text())
    assert rec['model_sha']==sha(model) and rec['train_sha']==sha(trainfile) and rec['script_sha']==sha(Path(__file__))
    return dict(np.load(model))

def estimate(x,rows,lanes,params):
    raw=design(x,rows,lanes)
    z=((raw-params['mean'])/params['sd']).clip(-6,6)
    return features(z,params['w'],params['phase'])@params['beta']

if __name__=='__main__':freeze()
