"""Predict a 4.2–10 s clearance failure using only hand readings available at 4.2 s."""
import json
from pathlib import Path
import sys
import subprocess
import time
import hashlib

import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

folder=Path(__file__).resolve().parent
source=folder.parent/'第二十三轮'
sys.path.insert(0,str(source/'手部转角估计'))
sys.path.insert(0,str(folder.parents[1]))
from estimate import features,read,write
from palm_mesh_review import fixed_geometry
seeds={'fit':835217,'A':467392,'B':751863}
dest=folder/'起手手感近掌预估两批.json'
weightfile=folder/'起手手感近掌权重.npz'
kinds=('prior','encoder','fused')


def load(label):
    stem='fusion_observer23_'+label
    files=[source/(stem+'.json'),source/(stem+'_past2.npz'),folder/(stem+'_trace.npz')]
    if not all(f.exists() for f in files[:2]):
        return
    if not files[-1].exists():
        subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=9',
            '3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'+files[-1].name,
            str(folder)+'/'],check=True,timeout=180)
    report=json.loads(files[0].read_text())
    d=read(files[1])
    assert report['seed']==int(d['seed'])==seeds[label]
    np.testing.assert_array_equal([r['condition'] for r in report['rows']],d['names'])
    assert all(not np.any(r['invalid']) for r in report['rows'])
    n=report['n']
    drops=np.array([r['first_drop_tick'] for r in report['rows']]).ravel()
    np.testing.assert_array_equal(drops>0,np.array([r['drops'] for r in report['rows']]).ravel())
    with np.load(files[2]) as t:
        np.testing.assert_array_equal(t['pose_ticks'],np.arange(1,3001))
        layout=t['layout'].ravel()
        np.testing.assert_array_equal(np.sort(layout),np.arange(len(layout)))
        p=t['pose'][:500,layout]
    model,data,geoms,cube,address=fixed_geometry()
    near=np.full(len(layout),-1)
    for i in range(len(layout)):
        end=min(500,drops[i]-1) if drops[i]>0 else 500
        for tick,state in enumerate(p[:end,i],1):
            data.qpos[address:address+7]=state[[0,1,2,6,3,4,5]]
            mujoco.mj_kinematics(model,data)
            if any(mujoco.mj_geomDistance(model,data,g,cube,.25,None)<=.001 for g in geoms):
                near[i]=tick
                break
    idx,=np.flatnonzero(d['ticks']==210)
    d['take']=np.array([idx])
    X={kind:features(d,kind)[0] for kind in kinds[1:]}
    eligible=((near<0)|(near>210))&((drops<=0)|(drops>210))
    future_near=near>210
    dropped=(drops>210)&(drops<=500)
    return X,eligible,future_near|dropped,future_near,dropped,np.repeat(d['names'],n)


def train():
    batch=load('fit')
    if batch is None:
        return
    X,take,event,*_=batch
    y=event[take].astype(float)
    weights={'prior':np.array([np.mean(y)]),'fit_seed':np.array(seeds['fit'])}
    assert 0<np.mean(y)<1
    for k,x in X.items():
        mean=x[take].mean(0)
        scale=np.maximum(.005,x[take].std(0))
        z=np.clip((x[take]-mean)/scale,-5,5).astype(float)
        def loss(w):
            logits=z@w[1:]+w[0]
            residual=expit(logits)-y
            return (np.logaddexp(0,logits).sum()-y@logits+5*np.dot(w[1:],w[1:]),
                    np.r_[residual.sum(),z.T@residual+10*w[1:]])
        result=minimize(loss,np.zeros(z.shape[1]+1),jac=True,method='L-BFGS-B',options={'maxiter':1500})
        assert result.success,result.message
        weights.update({k+'_mean':mean,k+'_scale':scale,k+'_coef':result.x})
    tmp=weightfile.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**weights)
    tmp.replace(weightfile)


def evaluate(label):
    batch=load(label)
    if batch is None:
        return
    X,take,event,near,drop,names=batch
    with np.load(weightfile) as w:
        assert int(w['fit_seed'])==seeds['fit']!=seeds[label]
        prob={'prior':np.full(len(event),float(w['prior'][0]))}
        for k,x in X.items():
            z=np.clip((x-w[k+'_mean'])/w[k+'_scale'],-5,5)
            coef=w[k+'_coef']
            prob[k]=expit(z@coef[1:]+coef[0])
    records={}
    for name in np.unique(names):
        select=take&(names==name)
        records[str(name)]=dict(n=int((names==name).sum()),eligible=int(select.sum()),near=int(near[select].sum()),
           dropped=int(drop[select].sum()),trial=np.flatnonzero(take[names==name]).tolist(),event=event[select].astype(int).tolist(),
           prob={k:v[select].tolist() for k,v in prob.items()})
    return dict(seed=seeds[label],sha256=hashlib.sha256(weightfile.read_bytes()).hexdigest(),records=records)


def pool(results):
    assert len(set(r['sha256'] for r in results))==1
    rows={}
    for name in results[0]['records']:
        records=[r['records'][name] for r in results]
        y=np.concatenate([r['event'] for r in records])
        out=dict(n=sum(r['n'] for r in records),eligible=len(y),events=int(y.sum()),scores={})
        losses={}
        for k in kinds:
            p=np.concatenate([r['prob'][k] for r in records])
            losses[k]=(p-y)**2
            n1=int(y.sum())
            auc=(rankdata(p)[y==1].sum()-n1*(n1+1)/2)/(n1*(len(y)-n1)) if 0<n1<len(y) else None
            out['scores'][k]=dict(brier=float(losses[k].mean()),auc=auc)
        diff=np.split(losses['encoder']-losses['fused'],[records[0]['eligible']])
        rng=np.random.default_rng(731528)
        draw=sum(rng.choice(d,(12000,len(d))).sum(1) for d in diff)/len(y)
        out['fused_brier_gain']=dict(mean=float(np.concatenate(diff).mean()),
                                     ci=np.quantile(draw,[.025,.975]).tolist())
        rows[name]=out
    return dict(training=seeds['fit'],tests=[r['seed'] for r in results],rows=rows,weights_sha256=results[0]['sha256'])


if __name__=='__main__':
    while not dest.exists():
        try:
            if not weightfile.exists():
                train()
            if weightfile.exists():
                for label in ['A','B']:
                    path=folder/f'起手近掌_{label}.json'
                    if not path.exists():
                        r=evaluate(label)
                        if r is not None:
                            write(path,r)
                paths=[folder/f'起手近掌_{label}.json' for label in 'AB']
                if all(p.exists() for p in paths):
                    write(dest,pool([json.loads(p.read_text()) for p in paths]))
                    break
        except (subprocess.SubprocessError,EOFError,json.JSONDecodeError) as e:
            print(e,flush=True)
        time.sleep(45)
