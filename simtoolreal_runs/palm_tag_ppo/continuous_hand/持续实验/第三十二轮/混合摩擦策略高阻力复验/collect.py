"""Verify warm start and two frozen PPO checkpoints under the held-out high-friction condition."""
import json,hashlib,subprocess,time
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from zipfile import BadZipFile
import numpy as np
here=Path(__file__).resolve().parent
root=here.parent
spec=spec_from_file_location('highmu_statistics',root/'掌面高摩擦/collect.py')
audit=module_from_spec(spec)
spec.loader.exec_module(audit)
names=['reference','normal','mixed']
target=root/'混合摩擦策略高阻力两批.json'
hashes=json.loads((here/'hashes.json').read_text())

def review():
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=10 -o BatchMode=yes',
        *['--include=fusion_transfer32'+k for k in ['*.json','*_successful_poses.npz','*_initial.npz','*_modes.npy']],
        '--exclude=*','3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(root)+'/'],check=True,timeout=220)
    paths=[];batches=[]
    for lab,seed in zip('AB',[593862,284671]):
        stem='fusion_transfer32_'+lab
        q=audit.quiet(stem,root,names,96,seed)
        if q is None:return
        path=root/(stem+'.json')
        r=audit.load(path)
        assert (r['n'],r['seed'],r['steps'])==(96,seed,3000)
        assert r['guard_cost_max']==0 and r['high_pair']==[1.2,1.2] and r['readback_envs']==[96]*3
        assert [k['sha256'] for k in r['model_files']]==hashes and r['finger_mu']==[.65,.5,.5,.35,.5]
        assert r['coupon_hash']==hashlib.sha256((root/'掌面高摩擦/fusion_highmu32_coupon.json').read_bytes()).hexdigest()
        assert min(audit.load(root/(stem+'_ground.json'))['floor_clearance_lower_bound_mm'])>2
        with np.load(root/(stem+'_initial.npz')) as z:
            assert z['layout'].shape==(3,96) and np.all(np.load(root/(stem+'_modes.npy'))[z['layout']]==3)
            for key in ('pose','joints'):
                np.testing.assert_array_equal(z[key],np.broadcast_to(z[key][0],z[key].shape))
        g=audit.load(root/(stem+'_gates.json'))
        assert g['seed']==seed
        for j,(row,gate) in enumerate(zip(r['rows'],g['rows'])):
            assert row['condition']==gate['condition']==names[j] and row['finger_lag_ms']==[0,80,60,40,20]
            assert row['checkpoint_sha256']==hashes[j] and not any(row['invalid'])
            ok=(np.asarray(gate['first_drop_tick'])>3000)&(np.asarray(gate['first_slow_end_tick'])>3000)&(np.asarray(row['turns'])>=6)&(np.asarray(row['last10'])>=1)
            np.testing.assert_array_equal(ok,row['passed'])
        arc=root/(stem+'_successful_poses.npz')
        if not arc.exists():return
        if not arc.with_name(arc.stem+'_clearance.json').exists():audit.analyze(arc)
        paths.append(path);batches.append(q)
    pairs=[(1,2),(0,2)]
    audit.save(target,dict(names=names,hashes=hashes,seeds=[593862,284671],high_pair=[1.2,1.2],
        metrics=audit.pool(batches,names,pairs),clearance=audit.evaluate(paths,names,[(names[i],names[j]) for i,j in pairs])))
if __name__=='__main__':
    while not target.exists():
        try:review()
        except (subprocess.SubprocessError,BadZipFile,EOFError,json.JSONDecodeError) as exc:print(exc,flush=True)
        if not target.exists():time.sleep(40)
