"""Validate matched training budgets, independent starts, and exact full-minute and clearance outcomes."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from zipfile import BadZipFile
import numpy as np

here=Path(__file__).resolve().parent
out=here.parent
spec=spec_from_file_location('friction_summary',out.parent/'第三十二轮/掌面高摩擦/collect.py')
review=module_from_spec(spec)
spec.loader.exec_module(review)
remote='a800:/fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/run/'
prefix='fusion_slowpalm33'
target=out/'近掌慢转优化两批.json'
names=['reference','ordinary','near_slow']
seeds=[462915,794628]
warm='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
def check_initial(stem,r):
    with np.load(out/(stem+'_initial.npz')) as z:
        assert int(z['seed'])==r['seed'] and z['layout'].shape==(len(r['rows']),r['n'])
        for key in ('pose','joints'):
            np.testing.assert_array_equal(z[key],np.broadcast_to(z[key][0],z[key].shape))
    assert r['warm_sha256']==warm and r['shift_mm']==[-.6,6.6,5.1]
    assert r['first_modifiable_tick']==210 and r['full_weight_tick']==230
    assert r['proximity_m']==.003 and r['motion_window_s']==.5 and r['forward_threshold_deg']==4
    assert r['readback_envs']==[r['n']]*len(r['rows']) and r['finger_mu']==[.65,.5,.5,.35,.5]
    assert r['coupon_sha']==hashlib.sha256((out/(prefix+'_coupon.json')).read_bytes()).hexdigest()
    assert all(row['finger_lag_ms']==[0,80,60,40,20] for row in r['rows'])
    mode=0 if r['palm_domain']=='normal' else 3
    assert np.all(np.load(out/(stem+'_modes.npy'))==mode)
def collect():
    subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=15',
        *['--include='+prefix+pat for pat in ('*.json','*_initial.npz','*_iter*.pt','*_modes.npy','*_successful_poses.npz')],
        '--exclude=*',remote,str(out)+'/'],check=True,timeout=340)
    finals=[warm]
    for name in names[1:]:
        prev=warm
        for i in range(1,7):
            stem=prefix+'_'+name+'_train_'+str(i)
            p=out/(stem+'.json')
            weight=out/(prefix+'_'+name+'_iter%02d.pt'%i)
            if not p.exists() or not weight.exists():return
            r=review.load(p)
            assert (r['seed'],r['n'],r['steps'])==(583267+i*223,128,1500)
            assert r['model_files'][0]['sha256']==prev and r['training']['valid_decisions']>0
            assert r['training']['decision_steps']==258==r['decisions_after_switch']
            assert len(r['exposure'])==128 and max(r['exposure'])>0
            if name=='ordinary': np.testing.assert_array_equal(r['charge'],np.zeros(128))
            else:np.testing.assert_allclose(r['charge'],r['exposure'],atol=1e-7)
            check_initial(stem,r)
            prev=hashlib.sha256(weight.read_bytes()).hexdigest()
        finals.append(prev)
    results={}
    for domain in ('normal','high'):
        batches=[];paths=[]
        for lab,seed in zip('AB',seeds):
            stem=f'{prefix}_{lab}_{domain}'
            path=out/(stem+'.json');arc=out/(stem+'_successful_poses.npz')
            if not all(p.exists() for p in (path,arc,out/(stem+'_quiet.json'),out/(stem+'_ground.json'),out/(stem+'_gates.json'))):return
            r=review.load(path);q=review.load(out/(stem+'_quiet.json'));g=review.load(out/(stem+'_gates.json'))
            assert (r['seed'],r['n'],r['steps'],r['palm_domain'])==(seed,128,3000,domain)
            assert q['seed']==g['seed']==seed and q['names']==names
            assert min(review.load(out/(stem+'_ground.json'))['floor_clearance_lower_bound_mm'])>2
            assert [v['sha256'] for v in r['model_files']]==finals
            check_initial(stem,r)
            output={key:[] for key in ('passed','dropped','late_quiet','early_quiet','clear_after_10s')}
            if not arc.with_name(arc.stem+'_clearance.json').exists():review.analyze(arc)
            gap=review.load(arc.with_name(arc.stem+'_clearance.json'))
            assert gap['near_tick_edges']==[0,30,100,200,500,3000]
            for j,(row,gate) in enumerate(zip(r['rows'],g['rows'])):
                assert row['condition']==gate['condition']==names[j] and not any(row['invalid'])
                drop=np.array(gate['first_drop_tick'])<=3000
                ok=(~drop)&(np.array(gate['first_slow_end_tick'])>3000)&(np.array(row['turns'])>=6)&(np.array(row['last10'])>=1)
                np.testing.assert_array_equal(ok,row['passed'])
                np.testing.assert_array_equal(ok,[v['passed'] for v in q['trials'][j]])
                clear=np.zeros(128,dtype=bool)
                for arm,trial,counts in zip(gap['arms'],gap['trials'],gap['near_ticks_per_bin']):
                    if arm==names[j]:clear[trial]=counts[-1]==0
                assert not (clear&~ok).any()
                for k,v in [('passed',ok),('dropped',drop),('clear_after_10s',clear),
                        ('late_quiet',[v['late_any'] for v in q['trials'][j]]),('early_quiet',[v['early_any'] for v in q['trials'][j]])]:
                    output[k].append(v)
            batches.append({k:np.asarray(v,dtype=bool) for k,v in output.items()})
            paths.append(path)
        results[domain]=dict(metrics=review.pool(batches,names,[(1,2),(0,2)]),
            clearance=review.evaluate(paths,names,[(names[1],names[2]),(names[0],names[2])]))
    review.save(target,dict(names=names,seeds=seeds,hashes=finals,primary='normal surface, strict minute near_slow minus ordinary',domains=results))
if __name__=='__main__':
    while not target.exists():
        try:collect()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as exc:print(exc,flush=True)
        if not target.exists():time.sleep(55)
