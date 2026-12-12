"""Verify model ancestry, seed pairing, physical conditions, and strict minute scores."""
from importlib.util import module_from_spec, spec_from_file_location
import hashlib
import json
from pathlib import Path
import subprocess
import time
from zipfile import BadZipFile
import numpy as np

here=Path(__file__).resolve().parent
out=here.parent
rounds=out.parent
spec=spec_from_file_location('score',rounds/'第三十二轮/掌面高摩擦/collect.py')
score=module_from_spec(spec)
spec.loader.exec_module(score)
remote='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
prefix='fusion_handoff34'
warm='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
names=['reference','ordinary','recovery']
seeds=[971635,385274]
target=out/'换指恢复训练两批.json'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit(stem, n, seed, steps, domain, branches, hashes):
    r=score.load(out/(stem+'.json'))
    assert (r['n'],r['seed'],r['steps'],r['friction_domain'])==(n,seed,steps,domain)
    assert r['normal_support'] and r['fixed_pair_coupon_sha']==sha(rounds/'第三十一轮/分离掌面摩擦/fusion_friction31_coupon.json')
    assert r['readback_envs']==[n]*len(branches) and r['finger_mu']==[.65,.5,.5,.35,.5]
    assert r['guard_ticks']==[211,500] and r['guard_distance_m']==.004
    assert r['fade_last_ticks']==[480,500] and r['first_modifiable_tick']==210 and r['risk_net_deg']==[15,45]
    assert r['reward_chunk_deg']==3 and r['reward_cap']==.2 and r['warm_sha256']==warm
    assert [v['condition'] for v in r['rows']]==branches
    assert [v['sha256'] for v in r['model_files']]==hashes
    assert all(row['finger_lag_ms']==[0,80,60,40,20] for row in r['rows'])
    modes=np.load(out/(stem+'_modes.npy'))
    assert modes.shape==(len(branches)*n,) and np.all(modes==(1 if domain=='normal' else 2))
    with np.load(out/(stem+'_initial.npz')) as z:
        assert z['layout'].shape==(len(branches),n) and int(z['seed'])==seed
        for k in ('pose','joints'):
            np.testing.assert_array_equal(z[k],np.broadcast_to(z[k][0],z[k].shape))
        jitter=z['jitter_m'].copy()
    return r,jitter

def collect():
    patterns=['*.json','*_iter*.pt','*_modes.npy','*_initial.npz','*_successful_poses.npz']
    subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=12',
        *['--include='+prefix+s for s in patterns],'--exclude=*',remote,str(out)+'/'],check=True,timeout=300)
    finals=[warm]
    offsets={}
    for b in names[1:]:
        prev=warm
        for it in range(1,7):
            head=prefix+'_'+b
            stem=head+'_train_'+str(it)
            ck=out/(head+'_iter%02d.pt'%it)
            if not (out/(stem+'.json')).exists() or not ck.exists():return
            r,j=audit(stem,128,312974+127*it,500,'normal',[b],[prev])
            if it in offsets:np.testing.assert_array_equal(offsets[it],j)
            offsets[it]=j
            assert r['training']['decision_steps']==58 and r['training']['valid_decisions']>0
            charge=np.asarray(r['charge'])
            np.testing.assert_allclose(charge,r['exposure'] if b=='recovery' else np.zeros(128),atol=1.e-7)
            if b=='recovery':assert max(r['positive'])>0 and max(r['negative'])>0
            prev=sha(ck)
        finals.append(prev)
    domains={}
    for domain in ('normal','zero'):
        samples=[]
        paths=[]
        for label,seed in zip('AB',seeds):
            stem=f'{prefix}_{label}_{domain}'
            if not all((out/(stem+s)).exists() for s in ['.json','_quiet.json','_ground.json','_gates.json','_successful_poses.npz']):return
            r,j=audit(stem,128,seed,3000,domain,names,finals)
            if seed in offsets:np.testing.assert_array_equal(offsets[seed],j)
            offsets[seed]=j
            q=score.load(out/(stem+'_quiet.json'))
            gates=score.load(out/(stem+'_gates.json'))
            assert q['seed']==gates['seed']==seed and q['names']==names
            assert min(score.load(out/(stem+'_ground.json'))['floor_clearance_lower_bound_mm'])>2
            values={k:[] for k in ('passed','qualified_at_4p2','qualified_at_10','dropped','late_quiet')}
            for i,(row,g) in enumerate(zip(r['rows'],gates['rows'])):
                assert g['condition']==names[i] and row['checkpoint_sha256']==finals[i] and not any(row['invalid'])
                drop=np.asarray(g['first_drop_tick'])
                slow=np.asarray(g['first_slow_end_tick'])
                gate=np.minimum(drop,slow)
                passed=(gate>3000)&(np.asarray(row['turns'])>=6)&(np.asarray(row['last10'])>=1)
                np.testing.assert_array_equal(passed,row['passed'])
                for k,v in [('passed',passed),('qualified_at_4p2',gate>210),('qualified_at_10',gate>500),
                            ('dropped',drop<=3000),('late_quiet',[t['late_any'] for t in q['trials'][i]])]:
                    values[k].append(v)
            samples.append({k:np.array(v,dtype=bool) for k,v in values.items()})
            arc=out/(stem+'_successful_poses.npz')
            if not arc.with_name(arc.stem+'_clearance.json').exists():score.analyze(arc)
            paths.append(out/(stem+'.json'))
        domains[domain]=dict(metrics=score.pool(samples,names,[(1,2),(0,2)]),
            clearance=score.evaluate(paths,names,[('ordinary','recovery'),('reference','recovery')]))
    score.save(target,dict(primary='normal support, strict minute, recovery minus ordinary',seeds=seeds,hashes=finals,names=names,domains=domains))
if __name__=='__main__':
    while not target.exists():
        try:collect()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as exc:print(exc,flush=True)
        if not target.exists():time.sleep(55)
