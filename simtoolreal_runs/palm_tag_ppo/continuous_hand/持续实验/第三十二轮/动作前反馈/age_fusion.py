"""Fit delay-specific encoder-plus-touch observers, then validate on two new trajectory seeds."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from predict import fit,predict,score,store

columns=list(range(14,19))+list(range(26,31))
test_seeds=[618592,409387]
manifest=store/'按延迟融合的冻结记录.json'
archive=store/'按延迟融合的预测权重.npz'

def inputs(stem,seed):
    r=json.loads((store/(stem+'.json')).read_text())
    with np.load(store/(stem+'_pairs.npz')) as z:
        assert int(z['seed'])==r['seed']==seed and r['steps']==1500 and r['n']==64
        buf,live,motion=z['inputs'],z['live'],z['motion']
        np.testing.assert_array_equal(z['ticks'],np.arange(600,1500,5))
    with np.load(store/(stem+'_initial.npz')) as z:
        for key in ['pose','joints']:
            np.testing.assert_array_equal(z[key],np.broadcast_to(z[key][0],z[key].shape))
    blocks=[]
    for domain in range(2):
        x=buf[:,domain].astype(float)
        enabled=live[:,domain]
        mask=enabled[:-2]&enabled[1:-1]&enabled[2:]
        fresh=x[2:][mask]
        frames=[fresh]
        for lag in (1,2):
            delayed=fresh.copy()
            delayed[:,columns]=x[2-lag:len(x)-lag][mask][:,columns]
            frames.append(delayed)
        blocks.append((frames,(motion[2:,domain][mask]<-1).astype(float),np.nonzero(mask)[1]))
    return blocks

def get_weights():
    if not manifest.exists():
        frames,y,_=inputs('fusion_sense32_fit',592147)[0]
        models=[fit(x,y,'fusion') for x in frames]
        packed={str(i)+'_'+k:v for i,m in enumerate(models) for k,v in m.items()}
        tmp=archive.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**packed)
        tmp.replace(archive)
        record=dict(weights=hashlib.sha256(archive.read_bytes()).hexdigest(),
            fit_seed=592147,tests=test_seeds,windows_each=len(y),reverse=int(y.sum()),
            training_sha=hashlib.sha256((store/'fusion_sense32_fit_pairs.npz').read_bytes()).hexdigest(),
            code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            feature_code_sha=hashlib.sha256(Path(__file__).with_name('predict.py').read_bytes()).hexdigest())
        tmp=manifest.with_suffix('.tmp')
        tmp.write_text(json.dumps(record,indent=2));tmp.replace(manifest)
    record=json.loads(manifest.read_text())
    assert record['weights']==hashlib.sha256(archive.read_bytes()).hexdigest()
    assert record['code_sha']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert record['feature_code_sha']==hashlib.sha256(Path(__file__).with_name('predict.py').read_bytes()).hexdigest()
    with np.load(archive) as z:
        return [{k:(float(z[str(i)+'_'+k]) if k=='threshold' else z[str(i)+'_'+k])
                 for k in ['mu','sd','w','threshold']} for i in range(3)]

def validate():
    models=get_weights()
    data=[inputs('fusion_agesense32_'+lab,s) for lab,s in zip('CD',test_seeds)]
    rng=np.random.default_rng(916257)
    results={}
    for domain,name in enumerate(['normal','zero']):
        rows={}
        for delay in [0,1,2]:
            errors=[];counts=[];truth=[];base=[];adjusted=[]
            for batch in data:
                frames,y,trial=batch[domain]
                original=predict(frames[delay],'fusion',models[0])
                selected=predict(frames[delay],'fusion',models[delay])
                truth.append(y);base.append(original);adjusted.append(selected)
                counts.append(np.bincount(trial,minlength=64))
                errors.append(np.bincount(trial,weights=(original-y)**2-(selected-y)**2,minlength=64))
            den,num=0.,0.
            for n,err in zip(counts,errors):
                idx=rng.integers(64,size=(12000,64))
                num+=err[idx].sum(1);den+=n[idx].sum(1)
            rows[str(delay*100)]=dict(original=score(np.concatenate(truth),np.concatenate(base),models[0]['threshold']),
                age_matched=score(np.concatenate(truth),np.concatenate(adjusted),models[delay]['threshold']),
                original_minus_matched_brier=float(np.sum(errors)/np.sum(counts)),ci=np.quantile(num/den,[.025,.975]).tolist())
        assert rows['0']['original_minus_matched_brier']==0
        results[name]=rows
    p=store/'按延迟融合独立两批.json'
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(seeds=test_seeds,primary='normal, +100 ms: unadjusted minus delay-matched Brier',
        domains=results,freeze=json.loads(manifest.read_text())),indent=2,allow_nan=False))
    tmp.replace(p)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--freeze',action='store_true')
    if p.parse_args().freeze:
        get_weights();print(manifest.read_text())
    else:validate()
