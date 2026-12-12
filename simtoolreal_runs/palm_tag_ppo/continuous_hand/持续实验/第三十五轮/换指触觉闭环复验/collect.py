"""Audit sensor interventions and resample independent donor pairs within each seed."""
import json
import hashlib
import subprocess
import time
from pathlib import Path
from zipfile import BadZipFile
from importlib.util import module_from_spec,spec_from_file_location
import numpy as np

here=Path(__file__).resolve().parent
out=here.parent
spec=spec_from_file_location('base_review',out.parent/'第三十二轮/掌面高摩擦/collect.py')
review=module_from_spec(spec)
spec.loader.exec_module(review)
prefix='fusion_touchhandoff35'
target=out/'换指触觉扰动两批.json'
names=['own','copy','other','delay']
seeds=[927351,467128]
pairs_to_report=[(2,1),(3,1),(1,0)]
warm='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'

def audit(stem,n,seed,steps):
    r=review.load(out/(stem+'.json'))
    assert (r['n'],r['seed'],r['steps'],r['checkpoint_sha256'])==(n,seed,steps,warm)
    assert r['treatment_ticks']==[210,500] and r['extra_delay_ms']==200 and r['rewritten_frames']==290
    assert r['actor_input_checks']==(steps-30)//5 and r['readback_envs']==[n]*4
    assert r['coupon_hash']==hashlib.sha256((out.parent/'第三十二轮/掌面高摩擦/fusion_highmu32_coupon.json').read_bytes()).hexdigest()
    pairs=np.array(r['paired_donors'])
    np.testing.assert_array_equal(pairs,np.random.default_rng(np.random.SeedSequence([seed,398751])).permutation(n).reshape(-1,2))
    np.testing.assert_array_equal(np.sort(pairs.ravel()),np.arange(n))
    for i,(row,name) in enumerate(zip(r['rows'],names)):
        assert row['condition']==name and row['palm_mu']==.1 and row['cube_mu_at_palm']==row['cube_mu_at_fingers']==.8
        assert row['palm_support'] and row['pad_mu_by_finger']==[.65,.5,.5,.35,.5] and row['finger_lag_ms']==[0,80,60,40,20]
        changes=np.asarray(row['changed_20ms_frames'])
        assert changes.shape==(n,) and changes.min()>=0 and changes.max()<=290 and (changes.max()>0)==(i>=2)
        assert (max(row['mean_abs_touch_change_N'])>0)==(i>=2)
    with np.load(out/(stem+'_initial.npz')) as z:
        assert int(z['seed'])==seed and z['layout'].shape==(4,n)
        for key in ('pose','joints'):
            np.testing.assert_array_equal(z[key],np.broadcast_to(z[key][0],z[key].shape))
    modes=np.load(out/(stem+'_modes.npy'))
    assert modes.shape==(4*n,) and np.all(modes==0)
    return r,pairs

def inspect():
    remote='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
    subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=12',
        *['--include='+prefix+pat for pat in ('*.json','*_initial.npz','*_modes.npy','*_successful_poses.npz')],
        '--exclude=*',remote,str(out)+'/'],timeout=280,check=True)
    batches=[]
    for lab,seed in zip('AB',seeds):
        stem=prefix+'_'+lab
        if not all((out/(stem+ext)).exists() for ext in ('.json','_quiet.json','_ground.json','_gates.json','_successful_poses.npz')):return
        r,pairs=audit(stem,96,seed,3000)
        quiet=review.load(out/(stem+'_quiet.json'))
        gates=review.load(out/(stem+'_gates.json'))
        assert quiet['seed']==gates['seed']==seed and quiet['names']==names
        assert min(review.load(out/(stem+'_ground.json'))['floor_clearance_lower_bound_mm'])>2
        arc=out/(stem+'_successful_poses.npz')
        cp=arc.with_name(arc.stem+'_clearance.json')
        if not cp.exists():review.analyze(arc)
        clear=review.load(cp)
        outcomes={k:[] for k in ['passed','drop','qualified_at_4p2','qualified_at_10','qualified_at_12','late_quiet','full_clear_and_pass']}
        for i,(row,g) in enumerate(zip(r['rows'],gates['rows'])):
            assert g['condition']==names[i] and not any(row['invalid'])
            drop=np.asarray(g['first_drop_tick'])
            slow=np.asarray(g['first_slow_end_tick'])
            gate=np.minimum(drop,slow)
            passed=(gate>3000)&(np.asarray(row['turns'])>=6)&(np.asarray(row['last10'])>=1)
            np.testing.assert_array_equal(passed,row['passed'])
            np.testing.assert_array_equal(passed,[e['passed'] for e in quiet['trials'][i]])
            full=np.zeros(96,dtype=bool)
            for arm,trial,counts in zip(clear['arms'],clear['trials'],clear['near_ticks_per_bin']):
                if arm==names[i]:full[trial]=sum(counts)==0
            assert not (full&~passed).any()
            for key,val in [('passed',passed),('drop',drop<=3000),('qualified_at_4p2',gate>210),
                            ('qualified_at_10',gate>500),('qualified_at_12',gate>600),
                            ('late_quiet',[e['late_any'] for e in quiet['trials'][i]]),('full_clear_and_pass',full)]:
                outcomes[key].append(val)
        batches.append((pairs,{k:np.stack(v) for k,v in outcomes.items()}))
    rng=np.random.default_rng(648293)
    scores={}
    for k in batches[0][1]:
        arms=[b[k] for _,b in batches]
        scores[k]=dict(by_seed=[v.sum(1).tolist() for v in arms],comparisons=[])
        for i,j in pairs_to_report:
            diff=[(b[k][j].astype(float)-b[k][i])[pairs].mean(1) for pairs,b in batches]
            boots=sum(rng.choice(d,(12000,len(d))).mean(1) for d in diff)/2
            scores[k]['comparisons'].append(dict(left=names[i],right=names[j],delta=float(np.mean(diff)),
                                                 ci=np.quantile(boots,[.025,.975]).tolist()))
    review.save(target,dict(names=names,seeds=seeds,primary='correct copied own minus time-matched donor, full minute',
                            cluster='paired donor/recipient starting poses within seed',metrics=scores))
if __name__=='__main__':
    while not target.exists():
        try:inspect()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as exc:print(exc,flush=True)
        if not target.exists():time.sleep(50)
