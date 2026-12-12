"""Audit normal-force-preserving friction exposure, frozen weights and held-out minute tests."""
import json
import hashlib
import subprocess
import sys
import time
from pathlib import Path
from zipfile import BadZipFile
import numpy as np

here=Path(__file__).resolve().parent
out=here.parent
sys.path.insert(0,str(here.parents[2]))
from palm_mesh_review import analyze
from pad_clearance_compare import evaluate

prefix='fusion_fricppo31'
names=['reference','normal','mixed']
target=out/'掌面低摩擦训练两批.json'
warm='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
seeds=[623541,954672]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def validate_mask(stem,r):
    n=r['n']
    with np.load(out/(stem+'_initial.npz')) as z:
        order=z['layout']
        assert int(z['seed'])==r['seed']
        for k in ['pose','joints']:
            np.testing.assert_array_equal(z[k],np.broadcast_to(z[k][0],z[k].shape))
    mask=np.load(out/(stem+'_modes.npy'))[order]
    expect=np.ones_like(mask)
    if r['friction_domain']=='mixed':
        assert len(mask)==1
        ids=np.random.default_rng(np.random.SeedSequence([r['seed'],27841])).permutation(n)[:n//2]
        expect[0,ids]=2
    elif r['friction_domain']=='zero':
        expect[:]=2
    else:
        assert r['friction_domain']=='normal'
    np.testing.assert_array_equal(mask,expect)
    np.testing.assert_array_equal((mask==2).sum(1),r['zero_friction_counts'])
    assert r['readback_envs']==[n]*len(mask) and r['finger_mu']==[.65,.5,.5,.35,.5]
    assert r['normal_support'] and r['fixed_pair_coupon_sha']==sha(out/'分离掌面摩擦/fusion_friction31_coupon.json')
    assert r['warm_sha256']==warm and r['guard_distance_m']==.004 and r['guard_ticks']==[211,500]
    assert all(row['finger_lag_ms']==[0,80,60,40,20] for row in r['rows'])
def inspect():
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=15 -o BatchMode=yes',
        *['--include='+prefix+x for x in ['*.json','*_iter*.pt','*_initial.npz','*_modes.npy','*_successful_poses.npz']],
        '--exclude=*','3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(out)+'/'],check=True,timeout=300)
    final=[warm]
    for name in names[1:]:
        previous=warm
        for it in range(1,7):
            head=prefix+'_'+name
            stem=head+'_train_'+str(it)
            path=out/(stem+'.json')
            ck=out/(head+'_iter%02d.pt'%it)
            if not path.exists() or not ck.exists():return
            r=json.loads(path.read_text())
            assert (r['seed'],r['steps'],r['n'])==(497135+157*it,600,128) and r['friction_domain']==name
            assert r['model_files'][0]['sha256']==previous and r['training']['valid_decisions']>0 and r['guard_cost_max']>0
            validate_mask(stem,r)
            previous=sha(ck)
        final.append(previous)
    result=dict(names=names,seeds=seeds,trained_hashes=final,primary='mixed minus normal training under zero fixed-surface friction, strict minute',domains={})
    for domain in ['zero','normal']:
        paths=[]
        batches=[]
        for lab,seed in zip('AB',seeds,strict=True):
            stem=f'{prefix}_{lab}_{domain}'
            p=out/(stem+'.json')
            arc=out/(stem+'_successful_poses.npz')
            gp=out/(stem+'_gates.json')
            if not all(t.exists() for t in [p,gp,arc]):return
            r=json.loads(p.read_text())
            assert r['friction_domain']==domain and (r['seed'],r['steps'],r['n'])==(seed,3000,128)
            assert r['guard_cost_max']==0 and [m['sha256'] for m in r['model_files']]==final
            validate_mask(stem,r)
            if not arc.with_name(arc.stem+'_clearance.json').exists():analyze(arc)
            paths.append(p)
            g=json.loads(gp.read_text())
            assert g['seed']==seed
            arms=[]
            for gate,row,name in zip(g['rows'],r['rows'],names,strict=True):
                assert gate['condition']==row['condition']==name
                drop,slow=[np.array(gate[k]) for k in ['first_drop_tick','first_slow_end_tick']]
                passed=(drop>3000)&(slow>3000)&~np.array(row['invalid'])&(np.array(row['turns'])>=6)&(np.array(row['last10'])>=1)
                np.testing.assert_array_equal(passed,row['passed'])
                arms.append(dict(passed=passed,dropped=drop<=3000,qualified_12s=(drop>600)&(slow>600)))
            batches.append(arms)
        d=dict(clearance=evaluate(paths,names,[(names[1],names[2]),(names[0],names[2])]),metrics={})
        rng=np.random.default_rng(527916)
        for k in batches[0][0]:
            arr=[np.stack([v[k] for v in b]).astype(int) for b in batches]
            delta=[v[2]-v[1] for v in arr]
            draw=sum(rng.choice(x,(12000,len(x))).mean(1) for x in delta)/2
            d['metrics'][k]=dict(by_seed=[v.sum(1).tolist() for v in arr],delta_pp=float(np.mean(delta)*100),ci_pp=(100*np.quantile(draw,[.025,.975])).tolist())
        result['domains'][domain]=d
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(target)
if __name__=='__main__':
    while not target.exists():
        try:inspect()
        except (subprocess.SubprocessError, EOFError, BadZipFile, json.JSONDecodeError) as exc:print(exc,flush=True)
        if not target.exists():time.sleep(40)
