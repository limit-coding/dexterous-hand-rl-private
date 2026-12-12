"""Verify matched starts, real-time probabilities and equal exposure before scoring."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.special import expit

folder = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(folder.parents[1]), str(folder/'换指观测')]
from palm_mesh_review import analyze
from pad_clearance_compare import evaluate
from hand_features import predictors

names = ['reference', 'always', 'hand', 'yoked']
seeds = {'smoke':637941, 'A':816395, 'B':294781}
ticks = np.arange(210, 481, 5)
target = folder/'手感触发避掌两批.json'
frozen = folder/'提前400毫秒冻结模型.json'
spec = json.loads(frozen.read_text())
model = spec['models']['fused']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit(label):
    stem = 'fusion_gate29_' + label
    report = folder/(stem+'.json')
    if not all((folder/(stem+s)).exists() for s in ['.json','_risk.npz','_initial.npz']):
        return
    r = json.loads(report.read_text())
    n, steps = (12,650) if label=='smoke' else (128,3000)
    assert (r['seed'], r['n'], r['steps']) == (seeds[label],n,steps)
    assert r['decision_count']==55 and r['blend_last_tick']==519
    assert r['predictor_sha256']==sha(frozen)
    assert [f['sha256'] for f in r['model_files']]==[spec['reference_sha256'],sha(folder.parent/'第二十八轮/fusion_guardwidth28_w10_iter04.pt')]
    assert r['readback_envs']==[n]*4 and r['finger_mu']==[.65,.5,.5,.35,.5]
    assert r['separated_shapes']==[2,1,1,1,1,1,5] and r['radius_mm']==.5
    with np.load(folder/(stem+'_initial.npz')) as z:
        assert int(z['seed'])==r['seed'] and z['pose'].shape==(4,n,7)
        for k in ['pose','joints']:
            np.testing.assert_array_equal(z[k],np.broadcast_to(z[k][0],z[k].shape))
        np.testing.assert_allclose(z['offset_xyz_mm'],np.tile([-.6,6.6,5.1],(4,1)))
    with np.load(folder/(stem+'_risk.npz')) as z:
        probs,x,donor = z['prob'],z['x0'],z['donor']
        assert int(z['seed'])==r['seed'] and probs.shape==(55,n) and x.shape==(55,4,37)
    assert np.all(np.isfinite(probs)) and np.all((probs>=0)&(probs<=1))
    np.testing.assert_array_equal(np.sort(donor),np.arange(n))
    assert np.all(donor!=np.arange(n))
    for t,raw,prob in zip(ticks,x,probs[:,0],strict=True):
        v=predictors(raw[:,None,:],np.arange(t-15,t+1,5),np.array([3]),np.array([0]))['fused'][0]
        v=np.clip((v-model['mean'])/model['scale'],-5,5)
        np.testing.assert_allclose(expit(v@model['coef'][1:]+model['coef'][0]),prob,rtol=0,atol=2e-6)
    alarms=probs>=model['cut']
    first=np.where(alarms.any(0),ticks[np.argmax(alarms,axis=0)],-1)
    for row,name,start in zip(r['rows'],names,[np.full(n,-1),np.full(n,210),first,first[donor]],strict=True):
        assert row['condition']==name and row['hold_ticks']==30 and row['finger_lag_ms']==[0,80,60,40,20]
        np.testing.assert_array_equal(row['activation_tick'],start)
        dose=sum(np.where(start<0,0.,np.clip((t-start+5)/25.,0.,1.))*min(1.,(520-t)/25.) for t in range(210,520,5))
        np.testing.assert_allclose(row['activation_dose'],dose,atol=1e-10)
    count=int((first>=0).sum())
    if label=='smoke':
        return dict(seed=r['seed'],starts=n,triggered=count)
    arc=folder/(stem+'_successful_poses.npz')
    gates=folder/(stem+'_gates.json')
    if not arc.is_file() or not gates.is_file():
        return
    if not arc.with_name(arc.stem+'_clearance.json').exists():
        analyze(arc)
    g=json.loads(gates.read_text())
    assert g['seed']==r['seed']
    scores=[]
    for row,gate in zip(r['rows'],g['rows'],strict=True):
        assert row['condition']==gate['condition'] and not any(row['invalid'])
        drop,slow=(np.array(gate[k]) for k in ['first_drop_tick','first_slow_end_tick'])
        passed=(drop>3000)&(slow>3000)&(np.array(row['turns'])>=6)&(np.array(row['last10'])>=1)
        np.testing.assert_array_equal(passed,row['passed'])
        scores.append(dict(passed=int(passed.sum()), dropped=int((drop<=3000).sum()),median_turns=float(np.median(row['turns']))))
    return dict(seed=r['seed'],starts=n,triggered=count,scores=scores)

def run():
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=9 -o BatchMode=yes',
                    *['--include=fusion_gate29'+x for x in ['*.json','*_risk.npz','*_initial.npz','*_successful_poses.npz']],
                    '--exclude=*','3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(folder)+'/'],check=True,timeout=240)
    batches=[audit(label) for label in seeds]
    if all(batches):
        paths=[folder/f'fusion_gate29_{lab}.json' for lab in 'AB']
        pairs=[('yoked','hand'),('reference','hand'),('always','hand'),('reference','always')]
        result=dict(names=names,primary=pairs[0],smoke=batches[0],tests=batches[1:],clearance=evaluate(paths,names,pairs),
                    timing_control='cyclic shift within each batch; paired bootstrap intervals are descriptive')
        tmp=target.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
        tmp.replace(target)
if __name__=='__main__':
    while not target.is_file():
        try:
            run()
        except (subprocess.SubprocessError, EOFError, BadZipFile, json.JSONDecodeError) as exc:
            print(exc,flush=True)
        if not target.is_file():
            time.sleep(45)
