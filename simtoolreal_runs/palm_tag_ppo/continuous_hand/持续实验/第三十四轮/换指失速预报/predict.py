"""Predict first loss of spin continuity or hold in the next 500 ms from pre-action hand feedback."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import expit

here=Path(__file__).resolve().parent
source=here.parents[1]/'第二十九轮'
sys.path.insert(0,str(source/'换指观测'))
import alarm
from hand_features import predictors

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def dataset(label):
    stem=source/('fusion_sense29_'+label)
    r=json.loads(stem.with_suffix('.json').read_text())
    n=r['n']
    assert r['seed']==alarm.SEEDS[label] and r['checkpoint_sha256']==alarm.SHA and r['steps']==650
    with np.load(str(stem)+'_hand.npz') as z, np.load(str(stem)+'_initial.npz') as init:
        layout=z['layout']
        np.testing.assert_array_equal(layout,init['layout'])
        np.testing.assert_array_equal(init['pose'],np.broadcast_to(init['pose'][0],init['pose'].shape))
        assert int(z['seed'])==int(init['seed'])==r['seed'] and list(z['names'])==alarm.NAMES
        x,ticks,end=z['x'],z['ticks'],z['end']
        q=np.concatenate([init['pose'][:,:,3:].reshape(1,3*n,4),z['pose'][:,:,3:]],axis=0)
    np.testing.assert_array_equal(ticks,np.arange(30,650,5))
    assert x.shape==(124,3*n,37) and np.isfinite(x).all()
    rot=Rotation.from_quat(q.reshape(-1,4))
    dx=np.rad2deg((rot[3*n:]*rot[:-3*n].inv()).as_rotvec()[:,0]).reshape(650,3*n)
    cum=np.concatenate([np.zeros((1,3*n)),dx.cumsum(0)])
    rolling=cum[100:]-cum[:-100]
    slow=np.where((rolling<15).any(0),100+(rolling<15).argmax(0),651)
    drop=np.where(end>0,end,651)
    for i,row in enumerate(r['rows']):
        ids=slice(i*n,(i+1)*n)
        assert row['condition']==alarm.NAMES[i] and row['finger_lag_ms']==[0,80,60,40,20]
        np.testing.assert_array_equal(end[ids],row['first_drop_tick'])
        held=end[ids]<0
        np.testing.assert_allclose(rolling[:,ids].min(0)[held],np.array(row['min2'])[held],atol=.08)
    loss=np.minimum(slow,drop)
    live=(ticks[:,None]>=210)&(ticks[:,None]<=475)&(ticks[:,None]<drop[None,:])
    at_risk=live&(ticks[:,None]<loss[None,:])
    ti,li=np.nonzero(at_risk)
    t=ticks[ti]
    return dict(X=predictors(x,ticks,ti,li),y=(loss[li]<=t+25),li=li,t=t,n=n,loss=loss,
                near=slow,drop=drop,seed=r['seed'],x=x,ticks=ticks,live=live)

def run():
    path=here/'冻结权重.json'
    train=dataset('fit')
    fitfile=source/'fusion_sense29_fit_hand.npz'
    if not path.exists():
        m=alarm.fit(train)
        m.update(observation_ticks=[210,475],lead_ticks=25,endpoint='first rolling 2 s below 15 deg, or drop',
                 script_sha=sha(Path(__file__)),feature_sha=sha(source/'换指观测/hand_features.py'),archive_sha=sha(fitfile))
        alarm.write(path,m)
    m=json.loads(path.read_text())
    assert m['script_sha']==sha(Path(__file__)) and m['archive_sha']==sha(fitfile)
    tests=[]
    running=[]
    for label in 'AB':
        d=dataset(label)
        tests.append(alarm.test(m,d))
        ti,li=np.nonzero(d['live'])
        x=predictors(d['x'],d['ticks'],ti,li)['fused']
        p=m['models']['fused']
        prob=expit(np.clip((x-p['mean'])/p['scale'],-5,5)@p['coef'][1:]+p['coef'][0])
        starts=[]
        for i in range(3*d['n']):
            loss=int(d['loss'][i])
            flags=ti[(li==i)&(prob>=p['cut'])]
            first=int(d['ticks'][flags[0]]) if len(flags) else None
            starts.append(dict(loss=loss,first_alert=first))
        running.append((d['n'],starts))
    stats=alarm.pool(tests)
    for j,name in enumerate(alarm.NAMES):
        for row in stats['rows'][name]['scores'].values():
            row['slow_first']=row.pop('near_first')
        all_starts=[r for n,l in running for r in l[j*n:(j+1)*n]]
        # Emit at most the first alert per episode, with no online truth-based eligibility filter.
        flags=[r for r in all_starts if r['first_alert'] is not None]
        correct=[r for r in flags if 0<r['loss']-r['first_alert']<=25]
        stats['rows'][name]['first_alert_all_starts']=dict(starts=len(all_starts),alerts=len(flags),correct=len(correct),
            already_failed=sum(r['loss']<=r['first_alert'] for r in flags),
            too_early=sum(r['loss']>r['first_alert']+25 for r in flags))
    stats.update(primary='thumb high ring low, at-risk mean per-episode Brier gain of adding touch',
                 model_hash=sha(path),sources={l:sha(source/f'fusion_sense29_{l}_hand.npz') for l in ['fit','A','B']})
    alarm.write(here/'换指失速预报两批.json',stats)
    for name,report in stats['rows'].items():
        print(name,report['gains'][-1],report['first_alert_all_starts'])
if __name__=='__main__':run()
