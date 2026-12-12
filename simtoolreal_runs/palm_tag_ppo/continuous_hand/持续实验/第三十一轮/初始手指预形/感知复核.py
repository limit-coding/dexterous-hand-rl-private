"""Reconstruct the evidence for a load-bearing start using actual delivered five-pad readings."""
import hashlib
import json
import sys
import subprocess
import time
from pathlib import Path
from zipfile import BadZipFile
import numpy as np

here=Path(__file__).resolve().parent
out=here.parent
target=out/'预形后的首次指腹承力两批.json'
names=['original','closer','wider']
seeds=[417926,281504]
def get(lab,seed):
    stem=f'fusion_gripread31_{lab}'
    p=out/(stem+'.json')
    arc=out/(stem+'_sensors.npz')
    if not (p.exists() and arc.exists()):
        return
    r=json.loads(p.read_text())
    assert r['design_sha256']==hashlib.sha256((here/'frozen.json').read_bytes()).hexdigest()
    assert (r['n'],r['steps'],r['seed'])==(96,650,seed) and [x['condition'] for x in r['rows']]==names
    n=r['n']
    with np.load(arc) as z:
        assert z['received'].shape==(221,3*n,5) and int(z['seed'])==seed
        readings={k:np.expm1(z[k].astype(float)).reshape(221,3,n,5) for k in ['instant','received']}
        actor=z['actor']
        dx=z['dx'].reshape(220,3,n).astype(float)
        ended=z['ended'].reshape(220,3,n)
        np.testing.assert_array_equal(z['ticks'],np.arange(30,221,5))
        np.testing.assert_allclose(actor[:,:,14:19],z['received'][z['ticks']],atol=1e-6)
    ticks=np.arange(221)[:,None,None]
    end=np.where(ended.any(0),1+ended.argmax(0),651)
    for a,row in enumerate(r['rows']):
        drop=np.array(row['first_drop_tick'])
        np.testing.assert_array_equal(end[a]<=220,(drop>0)&(drop<=220))
    active=ticks<end[None,:,:]
    cum=np.concatenate([np.zeros((1,3,n)),np.cumsum(dx,axis=0)*180/np.pi])
    eligible=(end>210)&((cum[100:211]-cum[:111]).min(0)>=15)
    scores=dict(qualified_4p2=eligible)
    for key,f in readings.items():
        assert np.isfinite(f).all() and f.min()>=0 and f.max()<20.001
        contact=f>=.29999
        opposed=contact[:,:,:,0]&contact[:,:,:,1:].any(3)&active
        scores[key+'_at_release']=opposed[30]
        scores[key+'_first_stroke_opposed']=opposed[30:51].mean(0)
        scores[key+'_index_at_release']=contact[30,:,:,1]&active[30]
        scores[key+'_ring_at_release']=contact[30,:,:,3]&active[30]
    return scores

def run():
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=12 -o BatchMode=yes',
        '--include=fusion_gripread31*.json','--include=fusion_gripread31*_initial.npz','--include=fusion_gripread31*_sensors.npz',
        '--exclude=*','3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(out)+'/'],check=True,timeout=230)
    tests=[get(l,s) for l,s in zip('AB',seeds,strict=True)]
    if not all(tests):return
    rng=np.random.default_rng(189746)
    result=dict(names=names,seeds=seeds,n_each=192,threshold_N=.3,first_stroke_ticks=[30,50],
        primary='received, opposed contact fraction during first stroke; closer minus original',metrics={})
    for k in tests[0]:
        v=[d[k].astype(float) for d in tests]
        diff=[a[1]-a[0] for a in v]
        boot=sum(rng.choice(x,(12000,len(x))).mean(1) for x in diff)/2
        result['metrics'][k]=dict(means=np.concatenate(v,axis=1).mean(1).tolist(),by_seed=[a.mean(1).tolist() for a in v],
            closer_minus_original=float(np.mean(diff)),ci=np.quantile(boot,[.025,.975]).tolist())
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(target)
if __name__=='__main__':
    while not target.exists():
        try:run()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as e:print(e,flush=True)
        if not target.is_file():time.sleep(45)
