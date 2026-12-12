"""Audit the collision-pair manipulation and score two independently seeded matched tests."""
from pathlib import Path
import json
import sys
import subprocess
import time
from zipfile import BadZipFile

import numpy as np

folder=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(folder.parents[1]))
from palm_mesh_review import analyze
from pad_clearance_compare import evaluate

names=['ordinary','no_palm_support']
target=folder/'取消掌面支撑两批.json'
prefix='fusion_palmoff29'
def sync():
    patterns=['*.json','*_initial.npz','*_successful_poses.npz','*_support_mask.npy']
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=8 -o BatchMode=yes',
        *['--include='+prefix+x for x in patterns],'--exclude=*',
        '3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(folder)+'/'],check=True,timeout=210)
def audit(lab,seed):
    stem=prefix+'_'+lab
    path=folder/(stem+'.json')
    gates=folder/(stem+'_gates.json')
    arc=folder/(stem+'_successful_poses.npz')
    if not all(p.exists() for p in [path,gates,arc]):
        return
    r=json.loads(path.read_text())
    assert (r['seed'],r['steps'],r['n'])==(seed,3000,128)
    assert r['filter_readbacks']==[128]*2 and r['support_disabled']==[False,True] and r['readback_envs']==[128]*2
    assert r['filter_bits']==[1<<20,1<<21] and r['separated_shapes']==[2,1,1,1,1,1,5]
    assert r['checkpoint_sha256']=='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
    with np.load(folder/(stem+'_initial.npz')) as z:
        assert int(z['seed'])==seed
        for k in ['pose','joints']:
            np.testing.assert_array_equal(z[k][0],z[k][1])
        mask=np.load(folder/(stem+'_support_mask.npy'))
        np.testing.assert_array_equal(mask[z['layout']],np.broadcast_to([[False],[True]],(2,128)))
    clearance=arc.with_name(arc.stem+'_clearance.json')
    if not clearance.exists():
        analyze(arc)
    g=json.loads(gates.read_text())
    assert g['seed']==seed
    result=[]
    for name,row,gate in zip(names,r['rows'],g['rows'],strict=True):
        assert row['condition']==gate['condition']==name and row['finger_lag_ms']==[0,80,60,40,20]
        assert row['pad_mu_by_finger']==[.65,.5,.5,.35,.5] and row['rate_factor']==1.
        drop=np.array(gate['first_drop_tick'])<=3000
        slow=np.array(gate['first_slow_end_tick'])<=3000
        passed=~drop&~slow&~np.array(row['invalid'])&(np.array(row['turns'])>=6)&(np.array(row['last10'])>=1)
        np.testing.assert_array_equal(passed,row['passed'])
        result.append(dict(passed=passed,dropped=drop,turns=np.array(row['turns'])))
    return result
def run():
    sync()
    seeds=[193862,538214]
    data=[audit(l,s) for l,s in zip('AB',seeds,strict=True)]
    if not all(data):
        return
    paths=[folder/(prefix+'_'+l+'.json') for l in 'AB']
    out=dict(seeds=seeds,names=names,starts=256,metrics={},clearance=evaluate(paths,names,[tuple(names)]))
    rng=np.random.default_rng(194279)
    for key in data[0][0]:
        batches=[np.stack([row[key] for row in b]).astype(float) for b in data]
        delta=[b[1]-b[0] for b in batches]
        boot=sum(rng.choice(v,(12000,len(v))).mean(1) for v in delta)/2
        out['metrics'][key]=dict(mean_by_seed=[b.mean(1).tolist() for b in batches],
            delta=float(np.mean(delta)),ci=np.quantile(boot,[.025,.975]).tolist())
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False))
    tmp.replace(target)
if __name__=='__main__':
    while not target.exists():
        try:
            run()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as exc:
            print(exc,flush=True)
        if not target.exists():
            time.sleep(45)
